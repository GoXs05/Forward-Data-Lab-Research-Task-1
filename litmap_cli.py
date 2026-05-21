import argparse
import csv
import json
import os
import re
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from openai import OpenAI


SEMANTIC_SCHOLAR_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"


@dataclass
class Paper:
    paper_id: str
    title: str
    abstract: str
    year: Optional[int]
    venue: str
    authors: List[str]
    citation_count: int
    url: str


@dataclass
class SelectedPaper:
    paper: Paper
    covered_needs: List[str]
    coverage_scores: List[float]
    gain: float


def load_openai_client() -> OpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY in .env")
    return OpenAI(api_key=api_key)


def call_openai_json(client: OpenAI, model: str, system: str, user: str) -> Any:
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )

    text = response.choices[0].message.content.strip()

    # Edge case handling from model output
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    return json.loads(text)


def generate_evidence_needs(client: OpenAI,query: str,model: str,num_needs: int,) -> List[str]:
    system = (
        "You decompose research questions into evidence needs for academic literature search. "
        "Return only valid JSON."
    )
    user = f"""
        Given this research question:

        {query}

        Generate exactly {num_needs} evidence needs that a good set of scholarly papers should collectively cover.

        Requirements:
        - Each evidence need should be specific enough to evaluate paper coverage.
        - The evidence needs should be technical and research-oriented.
        - Focus on academic knowledge agents, scholarly search, literature review automation, RAG, citation grounding, verification, evaluation, and limitations.
        - Do NOT include case studies, real-world examples, applications, or domain-specific use cases as separate evidence needs.
        - Do NOT include broad vague needs like "algorithms and methods" unless tied to a concrete literature-search task.
        - Prefer evidence needs like:
        1. Scholarly search and academic paper retrieval systems
        2. Query understanding, query reformulation, and query expansion for scholarly search
        3. Retrieval augmented generation over scientific or academic papers
        4. Citation grounding, attribution, and evidence based generation
        5. Claim verification and factuality evaluation for literature synthesis
        6. Limitations, failure modes, and evaluation challenges of academic knowledge agents

        Return JSON in this format:
        {{
        "evidence_needs": [
            "need 1",
            "need 2"
        ]
        }}
    """
    data = call_openai_json(client, model, system, user)
    needs = data["evidence_needs"]
    if len(needs) != num_needs:
        needs = needs[:num_needs]
    return needs


def generate_semantic_scholar_query(client: OpenAI, query: str, needs: List[str], model: str) -> str:
    system = ("You write broad, recall-oriented Semantic Scholar search queries for AI, NLP, information retrieval, and scientific literature review papers. Return only valid JSON.")

    user = f"""
        Original research question:
        {query}

        Evidence needs:
        {json.dumps(needs, indent=2)}

        Write ONE broad Semantic Scholar search query.

        Goal:
        Retrieve a reasonably diverse candidate pool. The query should favor recall over precision because a later LLM step will score paper coverage.

        Rules:
        - Keep the query under 12 words.
        - Use broad academic-search terms, not a long sentence.
        - Avoid overly specific combinations that require every concept to appear.
        - Avoid terms that pull medical-only systematic reviews unless the user explicitly asks for medicine.
        - Prefer terms like:
        scholarly search
        scientific literature
        literature review
        retrieval augmented generation
        citation grounding
        LLM agents
        paper retrieval
        - Do NOT include terms like "case studies", "algorithms", "methods", "limitations", or "evaluation" unless they are essential.
        - Return JSON exactly like this:
        {{
        "query": "..."
        }}

        Good examples:
        {{"query": "scholarly search LLM agents literature review"}}
        {{"query": "scientific literature retrieval augmented generation"}}
        {{"query": "paper retrieval citation grounding literature review"}}
    """

    data = call_openai_json(client, model, system, user)
    return data["query"]


def search_semantic_scholar(query: str,limit: int,delay: float = 1.0,) -> List[Paper]:
    fields = ",".join(["paperId", "title", "abstract", "year", "venue", "authors", "citationCount", "url"])

    params = {"query": query, "limit": limit, "fields": fields}

    # Public unauthenticated endpoint: keep calls minimal and retry gently.
    for attempt in range(25):
        response = requests.get(SEMANTIC_SCHOLAR_SEARCH_URL, params=params, timeout=30)

        if response.status_code == 429:
            print(f"Semantic Scholar rate limited. Retrying...")
            time.sleep(delay)
            continue

        response.raise_for_status()
        raw = response.json().get("data", [])

        papers = []
        for item in raw:
            title = item.get("title") or ""
            abstract = item.get("abstract") or ""

            # Skip empty/low-information records.
            if not title.strip():
                continue

            authors = [author.get("name", "") for author in item.get("authors", []) if author.get("name")]

            papers.append(
                Paper(
                    paper_id=item.get("paperId") or "",
                    title=title,
                    abstract=abstract,
                    year=item.get("year"),
                    venue=item.get("venue") or "",
                    authors=authors,
                    citation_count=item.get("citationCount") or 0,
                    url=item.get("url") or "",
                )
            )

        return dedupe_papers(papers)

    raise RuntimeError("Semantic Scholar kept rate limiting after retries.")


def dedupe_papers(papers: List[Paper]) -> List[Paper]:
    seen = set()
    unique = []
    for paper in papers:
        key = paper.paper_id or paper.title.lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(paper)
    return unique


def paper_to_prompt_dict(paper: Paper) -> Dict[str, Any]:
    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "abstract": paper.abstract[:1800] if paper.abstract else "",
        "year": paper.year,
        "venue": paper.venue,
        "authors": paper.authors[:5],
        "citation_count": paper.citation_count,
    }


def score_paper_coverage(client: OpenAI,paper: Paper,query: str,needs: List[str],model: str,) -> List[float]:
    system = ("You judge how well an academic paper covers evidence needs for a literature search task. Return only valid JSON.")
    user = f"""
        Research question:
        {query}

        Evidence needs:
        {json.dumps(needs, indent=2)}

        Paper:
        {json.dumps(paper_to_prompt_dict(paper), indent=2)}

        For each evidence need, give a coverage score from 0.0 to 1.0:
        - 0.0 = not relevant to this need
        - 0.3 = weakly related
        - 0.6 = clearly relevant
        - 0.8 = strongly relevant
        - 1.0 = central/direct match

        Return JSON:
        {{
        "scores": [0.0, 0.5, ...]
        }}
    """
    data = call_openai_json(client, model, system, user)
    scores = data["scores"]

    if len(scores) != len(needs):
        raise ValueError(f"Expected {len(needs)} scores, got {len(scores)} for paper: {paper.title}")

    return [float(max(0.0, min(1.0, s))) for s in scores]


def compute_all_coverage_scores(client: OpenAI,papers: List[Paper],query: str,needs: List[str],model: str,score_delay: float,) -> List[List[float]]:
    matrix = []
    for idx, paper in enumerate(papers, start=1):
        print(f"Scoring paper {idx}/{len(papers)}: {paper.title[:80]}")
        scores = score_paper_coverage(client, paper, query, needs, model)
        matrix.append(scores)

        if score_delay > 0:
            time.sleep(score_delay)

    return matrix


def normalize_quality_scores(papers: List[Paper]) -> List[float]:
    if not papers:
        return []

    max_citations = max(p.citation_count for p in papers) or 1
    qualities = []

    for p in papers:
        citation_score = min(1.0, p.citation_count / max_citations)

        # Small recency boost, avoid overfavoring new papers.
        if p.year is None:
            recency_score = 0.3
        elif p.year >= 2024:
            recency_score = 1.0
        elif p.year >= 2020:
            recency_score = 0.7
        else:
            recency_score = 0.4

        quality = 0.7 * citation_score + 0.3 * recency_score
        qualities.append(quality)

    return qualities

# Note: This function still needs lots of tuning and experimentation for the reward values and thresholds. I just chose some starter values to demo.
def greedy_select(papers: List[Paper],coverage_matrix: List[List[float]],needs: List[str],max_selected: int,coverage_threshold: float,lambda_quality: float,) -> List[SelectedPaper]:
    selected_indices = []
    selected = []

    current_coverage = [0.0 for _ in needs]
    quality_scores = normalize_quality_scores(papers)

    for _ in range(min(max_selected, len(papers))):
        best_idx = None
        best_gain = -1.0

        for i, paper in enumerate(papers):
            if i in selected_indices:
                continue

            scores = coverage_matrix[i]

            # Coverage gain works by rewarding a paper when it newly covers an evidence need above the threshold.
            newly_covered = 0
            soft_gain = 0.0

            for j in range(len(needs)):
                was_covered = current_coverage[j] >= coverage_threshold
                would_be_covered = max(current_coverage[j], scores[j]) >= coverage_threshold

                if (not was_covered) and would_be_covered:
                    newly_covered += 1

                # Small soft gain still rewards improving weakly covered needs, but does not dominate the actual covered-need count.
                soft_gain += max(0.0, scores[j] - current_coverage[j])

            if newly_covered == 0:
                continue

            coverage_gain = newly_covered + 0.10 * soft_gain
            gain = coverage_gain + lambda_quality * quality_scores[i]

            if gain > best_gain:
                best_gain = gain
                best_idx = i

        if best_idx is None:
            break

        selected_indices.append(best_idx)

        scores = coverage_matrix[best_idx]
        current_coverage = [
            max(current_coverage[j], scores[j])
            for j in range(len(needs))
        ]

        covered_needs = [
            needs[j]
            for j, score in enumerate(scores)
            if score >= coverage_threshold
        ]

        selected.append(
            SelectedPaper(
                paper=papers[best_idx],
                covered_needs=covered_needs,
                coverage_scores=scores,
                gain=best_gain,
            )
        )

        # Stop early if every evidence need is covered above threshold.
        if all(score >= coverage_threshold for score in current_coverage):
            break

    return selected


def baseline_top_k_coverage(papers: List[Paper], coverage_matrix: List[List[float]], needs: List[str],k: int, coverage_threshold: float) -> int:
    top_k_matrix = coverage_matrix[: min(k, len(coverage_matrix))]
    covered = [False for _ in needs]

    for scores in top_k_matrix:
        for j, score in enumerate(scores):
            if score >= coverage_threshold:
                covered[j] = True

    return sum(covered)


def selected_coverage_count(selected: List[SelectedPaper], needs: List[str], coverage_threshold: float) -> int:
    covered = [False for _ in needs]

    for sp in selected:
        for j, score in enumerate(sp.coverage_scores):
            if score >= coverage_threshold:
                covered[j] = True

    return sum(covered)


def write_outputs(output_dir: str, query: str, search_query: str, needs: List[str], papers: List[Paper], coverage_matrix: List[List[float]],
                  selected: List[SelectedPaper], baseline_count: int, greedy_count: int, coverage_threshold: float):
    
    os.makedirs(output_dir, exist_ok=True)

    run_json = {
        "query": query,
        "semantic_scholar_query": search_query,
        "coverage_threshold": coverage_threshold,
        "evidence_needs": needs,
        "baseline_top_k_coverage": baseline_count,
        "greedy_coverage": greedy_count,
        "papers": [asdict(p) for p in papers],
        "coverage_matrix": coverage_matrix,
        "selected_papers": [
            {
                "paper": asdict(sp.paper),
                "covered_needs": sp.covered_needs,
                "coverage_scores": sp.coverage_scores,
                "gain": sp.gain
            }
            for sp in selected
        ]
    }

    with open(os.path.join(output_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run_json, f, indent=2, ensure_ascii=False)

    # CSV coverage matrix output so its easy tovisualize
    with open(os.path.join(output_dir, "coverage_matrix.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["title"] + needs)
        for paper, scores in zip(papers, coverage_matrix):
            writer.writerow([paper.title] + [f"{s:.3f}" for s in scores])

    # Markdown report (AI helped me format this)
    report_path = os.path.join(output_dir, "report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# LitMap Evidence-Coverage Retrieval Report\n\n")
        f.write(f"**Query:** {query}\n\n")
        f.write(f"**Semantic Scholar search query:** {search_query}\n\n")

        f.write("## Evidence needs\n\n")
        for idx, need in enumerate(needs, start=1):
            status = "covered" if any(
                sp.coverage_scores[idx - 1] >= coverage_threshold for sp in selected
            ) else "gap"
            f.write(f"{idx}. **[{status}]** {need}\n")
        f.write("\n")

        f.write("## Coverage comparison\n\n")
        f.write(f"- Baseline top-k coverage: {baseline_count}/{len(needs)} evidence needs\n")
        f.write(f"- Greedy coverage selection: {greedy_count}/{len(needs)} evidence needs\n\n")

        f.write("## Selected papers\n\n")
        for idx, sp in enumerate(selected, start=1):
            p = sp.paper
            f.write(f"### {idx}. {p.title}\n")
            f.write(f"{', '.join(p.authors[:5])} ({p.year}). {p.venue}\n")
            f.write(f"- Covered needs: {', '.join(sp.covered_needs) if sp.covered_needs else 'None above threshold'}\n")
            f.write(f"- Coverage scores: {', '.join(f'{s:.2f}' for s in sp.coverage_scores)}\n")
            f.write(f"- Gain: {sp.gain:.3f}\n")
            f.write(f"- URL: {p.url}\n\n")

    print(f"\nWrote outputs to: {output_dir}")
    print(f"Open report: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="LitMap: online-only evidence-coverage paper retrieval using Semantic Scholar + OpenAI."
    )
    parser.add_argument("--query", required=True, help="Research question / literature search query.")
    parser.add_argument("--papers", type=int, default=20, help="Number of papers to retrieve from Semantic Scholar.")
    parser.add_argument("--needs", type=int, default=6, help="Number of evidence needs to generate.")
    parser.add_argument("--max-selected", type=int, default=7, help="Maximum number of papers to select.")
    parser.add_argument("--coverage-threshold", type=float, default=0.6, help="Score threshold for marking a need covered.")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model for decomposition/scoring.")
    parser.add_argument("--output-dir", default="outputs", help="Directory to write outputs.")
    parser.add_argument("--s2-delay", type=float, default=1.0, help="Base delay for Semantic Scholar retry backoff.")
    parser.add_argument("--score-delay", type=float, default=0.0, help="Delay between OpenAI paper scoring calls.")
    parser.add_argument("--lambda-quality", type=float, default=0.05, help="Weight for citation/recency quality in greedy gain.")
    parser.add_argument("--s2-query", default=None, help="Optional manual Semantic Scholar query. If provided, skips OpenAI search-query generation.")
    args = parser.parse_args()

    client = load_openai_client()

    print("Generating evidence needs")
    needs = generate_evidence_needs(client=client, query=args.query, model=args.model, num_needs=args.needs)

    print("\nEvidence needs:")
    for i, need in enumerate(needs, start=1):
        print(f"{i}. {need}")

    if args.s2_query:
        search_query = args.s2_query
        print("\nUsing manual Semantic Scholar search query")
    else:
        print("\nGenerating compact Semantic Scholar search query")
        search_query = generate_semantic_scholar_query(client=client, query=args.query, needs=needs, model=args.model)

    print(f"Semantic Scholar query: {search_query}")

    print("\nSearching Semantic Scholar")
    papers = search_semantic_scholar(
        query=search_query,
        limit=args.papers,
        delay=args.s2_delay,
    )
    print(f"Retrieved {len(papers)} unique papers.")

    if not papers:
        raise RuntimeError("No papers retrieved")

    print("\nScoring coverage with LLM")
    coverage_matrix = compute_all_coverage_scores(client=client, papers=papers, query=args.query, needs=needs, model=args.model, score_delay=args.score_delay)

    print("\nRunning greedy coverage selection")
    selected = greedy_select(papers=papers, coverage_matrix=coverage_matrix, needs=needs, max_selected=args.max_selected, coverage_threshold=args.coverage_threshold, lambda_quality=args.lambda_quality)

    baseline_count = baseline_top_k_coverage(papers=papers, coverage_matrix=coverage_matrix, needs=needs, k=len(selected), coverage_threshold=args.coverage_threshold)

    greedy_count = selected_coverage_count(selected=selected, needs=needs, coverage_threshold=args.coverage_threshold)

    print("\nCoverage comparison:")
    print(f"Baseline top-k coverage: {baseline_count}/{len(needs)}")
    print(f"Greedy coverage selection: {greedy_count}/{len(needs)}")

    print("\nSelected papers:")
    for idx, sp in enumerate(selected, start=1):
        print(f"{idx}. {sp.paper.title}")
        print(f"Covered: {', '.join(sp.covered_needs) if sp.covered_needs else 'None above threshold'}")
        print(f"Gain: {sp.gain:.3f}")

    write_outputs(
        output_dir=args.output_dir,
        query=args.query,
        search_query=search_query,
        needs=needs,
        papers=papers,
        coverage_matrix=coverage_matrix,
        selected=selected,
        baseline_count=baseline_count,
        greedy_count=greedy_count,
        coverage_threshold=args.coverage_threshold
    )


if __name__ == "__main__":
    main()