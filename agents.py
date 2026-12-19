import json
import os
import re
from typing import TypedDict

import arxiv
import requests
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from rag import Store, pdf_pages

FIELDS = ["objective", "method", "dataset", "results", "limitations"]


class State(TypedDict, total=False):
    topic: str
    n: int
    uploads: list
    store: Store
    papers: list
    analyses: list
    comparison: str
    report: str


def llm(prompt, json_mode=False):
    model = ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.2"), temperature=0.1,
                       num_ctx=8192, format="json" if json_mode else None)
    return model.invoke(prompt).content


def research_agent(s: State):
    store, papers = Store(), []

    def add(title, authors, url, pages):
        if not any(t.strip() for _, t in pages):
            return  # PDF scanné : aucun texte exploitable
        pid = f"P{len(papers) + 1}"
        store.add(pid, pages)
        papers.append({"id": pid, "title": title, "authors": authors, "url": url})

    for name, data in s.get("uploads", []):
        add(name, "", "PDF importé", pdf_pages(data))

    if s["n"] > 0 and s["topic"]:
        search = arxiv.Search(query=s["topic"], max_results=s["n"],
                              sort_by=arxiv.SortCriterion.Relevance)
        for r in arxiv.Client().results(search):
            try:
                resp = requests.get(r.pdf_url, timeout=60)
                resp.raise_for_status()
                add(r.title, ", ".join(a.name for a in r.authors[:4]),
                    r.entry_id, pdf_pages(resp.content))
            except Exception as e:
                print(f"Article ignoré ({r.title}) : {e}")

    if not papers:
        raise ValueError("Aucun article exploitable. Changez le sujet ou importez un PDF.")
    return {"store": store, "papers": papers}


def analysis_agent(s: State):
    analyses = []
    for p in s["papers"]:
        chunks = {}
        for q in ["abstract objective contribution", "proposed method", "dataset experiments",
                  "results metrics", "limitations future work"]:
            for _, page, text in s["store"].search(q, k=2, pid=p["id"]):
                chunks[text] = page
        context = "\n\n".join(f"[{p['id']}, p.{pg}] {t}" for t, pg in chunks.items())
        raw = llm(
            "Analyze this paper using ONLY the excerpts. Return JSON with the keys "
            f"{FIELDS}. Each value is a short string ending with its source tag, "
            f"e.g. [{p['id']}, p.2]. Write 'not found' if absent. "
            f"For 'results', give the main numeric result if the excerpts contain one.\n\n{context}", True)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
        pages = sorted(set(chunks.values()))
        analyses.append({"id": p["id"], "pages": pages,
                         **{f: str(data.get(f, "not found")) for f in FIELDS}})
    return {"analyses": analyses}


def comparison_agent(s: State):
    text = llm(
        "Compare these paper analyses: similarities, differences, limitations, and potential "
        "research gaps (suggestions, not proven facts). Only compare numeric results if the "
        "dataset and metric are the same. Keep the source tags. "
        "'not found' means the excerpts did not contain the information; never infer that a paper "
        "has no limitations or lacks rigor. "
        "List a similarity ONLY if both analyses explicitly support it. If the papers address "
        "different tasks or domains, state that clearly instead of inventing similarities. "
        "Do not add any information, field or application that is not in the analyses. "
        "Research gaps must be based only on the analyses. Use Markdown with ### headings.\n\n"
        + json.dumps(s["analyses"], ensure_ascii=False))
    return {"comparison": text}


def invalid_citations(text, analyses):
    """Citations qui pointent vers une page jamais fournie au modèle."""
    valid = {(a["id"], p) for a in analyses for p in a["pages"]}
    found = re.findall(r"\[(P\d+), p\.\s*(\d+)\]", text)
    return sorted({f"[{i}, p.{p}]" for i, p in found if (i, int(p)) not in valid})


def report_agent(s: State):
    summary = [{"paper": p["title"], "objective": a["objective"]}
               for p, a in zip(s["papers"], s["analyses"])]
    intro = llm("Write a 2-3 sentence introduction for a literature review on "
                f"'{s['topic']}'. Describe each paper ONLY from its objective below; "
                "do not add any claim, field or application that is not stated. "
                "Do not expand or define any acronym (RAG always means Retrieval-Augmented "
                "Generation). Do not say the papers share a topic unless both objectives say so. "
                "Output only the introduction text, without any preamble.\n"
                + json.dumps(summary, ensure_ascii=False))
    intro = re.sub(r"^\s*Here is[^\n]*\n+", "", intro).strip()
    parts = [f"# Literature review: {s['topic']}", intro, "## Paper analyses"]
    for p, a in zip(s["papers"], s["analyses"]):
        parts.append(f"### {p['id']}. {p['title']}\n" +
                     "\n".join(f"- **{f.title()}**: {a[f]}" for f in FIELDS))
        parts.append("Pages analysées : " + ", ".join(
            f"[{a['id']}, p.{n}]" for n in a["pages"]))
    parts += ["## Comparison and research gaps", s["comparison"], "## References"]
    parts.append("\n".join(
        f"- [{p['id']}] " + (f"{p['authors']}. " if p["authors"] else "")
        + f"{p['title']}. {p['url']}" for p in s["papers"]))
    report = "\n\n".join(parts)
    bad = invalid_citations(report, s["analyses"])
    if bad:
        report += "\n\n> Citations à vérifier manuellement : " + ", ".join(bad)
    return {"report": report}


def build_graph():
    g = StateGraph(State)
    steps = [("research", research_agent), ("analysis", analysis_agent),
             ("compare", comparison_agent), ("write_report", report_agent)]
    previous = START
    for name, fn in steps:
        g.add_node(name, fn)
        g.add_edge(previous, name)
        previous = name
    g.add_edge(previous, END)
    return g.compile()


def answer(store, question, pids):
    hits = [h for pid in pids for h in store.search(question, k=3, pid=pid)]
    context = "\n\n".join(f"[{i}, p.{p}] {t}" for i, p, t in hits)
    sources = sorted({f"[{i}, p.{p}]" for i, p, _ in hits})
    text = llm("Answer using ONLY the excerpts and cite their tags. Answer per paper "
               "(P1, P2...). If a paper's excerpts do not contain the answer, say so for "
               f"that paper and do not guess.\n\n{context}\n\nQuestion: {question}")
    return text + "\n\nSources consultées : " + ", ".join(sources)
