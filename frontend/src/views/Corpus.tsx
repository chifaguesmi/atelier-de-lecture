import { useEffect, useState } from "react";
import { api } from "../api";
import { Chip, ErrorBox } from "../components/ui";
import type { Paper } from "../types";

export default function Corpus({ openId, onCompare }: { openId: string | null; onCompare: (id: string) => void }) {
  const [q, setQ] = useState(""); const [cat, setCat] = useState(""); const [y1, setY1] = useState(""); const [y2, setY2] = useState("");
  const [page, setPage] = useState(0);
  const [data, setData] = useState<{ total: number; items: Paper[] } | null>(null);
  const [sel, setSel] = useState<string | null>(openId);
  const [detail, setDetail] = useState<{ paper: Paper; graph_context: any } | null>(null);
  const [error, setError] = useState<unknown>(null);
  const PAGE = 15;

  useEffect(() => { if (openId) setSel(openId); }, [openId]);
  useEffect(() => {
    api.papers({ q, category: cat, year_min: y1 ? +y1 : undefined, year_max: y2 ? +y2 : undefined, limit: PAGE, offset: page * PAGE })
      .then(setData).catch(setError);
  }, [q, cat, y1, y2, page]);
  useEffect(() => { if (sel) api.paper(sel).then(setDetail).catch(setError); else setDetail(null); }, [sel]);

  const gc = detail?.graph_context;
  return (
    <>
      <h2>Corpus</h2>
      <p className="lede">Les articles indexés localement. Filtrez, ouvrez une fiche et explorez les articles liés.</p>
      <ErrorBox error={error} />
      <div className="panel"><div className="row">
        <div style={{ flex: 2, minWidth: 200 }}><label htmlFor="cq">Titre, résumé ou auteur</label><input id="cq" value={q} onChange={(e) => { setQ(e.target.value); setPage(0); }} /></div>
        <div style={{ width: 130 }}><label htmlFor="cc">Catégorie</label><select id="cc" value={cat} onChange={(e) => { setCat(e.target.value); setPage(0); }}><option value="">Toutes</option><option>cs.CL</option><option>cs.AI</option><option>cs.IR</option></select></div>
        <div style={{ width: 100 }}><label htmlFor="y1">Année min</label><input id="y1" type="number" value={y1} onChange={(e) => { setY1(e.target.value); setPage(0); }} /></div>
        <div style={{ width: 100 }}><label htmlFor="y2">Année max</label><input id="y2" type="number" value={y2} onChange={(e) => { setY2(e.target.value); setPage(0); }} /></div>
      </div></div>
      <div className="grid2">
        <div className="panel">
          {data && data.total === 0 ? <div className="notice">Aucun article. Lancez une ingestion depuis l'onglet Système ou modifiez les filtres.</div> :
            <table><thead><tr><th>Identifiant</th><th>Titre</th><th className="num">Année</th></tr></thead>
              <tbody>{data?.items.map((p) => <tr key={p.paper_id} className={sel === p.paper_id ? "sel" : ""}>
                <td><button className="chip link" onClick={() => setSel(p.paper_id)}>{p.paper_id}</button></td><td>{p.title}</td><td className="num">{p.year}</td></tr>)}</tbody></table>}
          <div className="row" style={{ marginTop: 10 }}>
            <button className="btn small ghost" disabled={page === 0} onClick={() => setPage(page - 1)}>Précédent</button>
            <span className="muted">{data ? `${data.total} articles · page ${page + 1}` : ""}</span>
            <button className="btn small ghost" disabled={!data || (page + 1) * PAGE >= data.total} onClick={() => setPage(page + 1)}>Suivant</button></div>
        </div>
        <div className="panel">
          {!detail ? <p className="muted">Sélectionnez un article pour voir sa fiche.</p> : <>
            <h3 style={{ marginTop: 0 }}>{detail.paper.title}</h3>
            <p className="muted">{detail.paper.authors.join(", ")} · {detail.paper.year} · {detail.paper.categories.map((c) => <Chip key={c}>{c}</Chip>)}</p>
            <p style={{ font: "15px/1.6 var(--serif)" }}>{detail.paper.abstract}</p>
            <p><a href={detail.paper.abs_url} target="_blank" rel="noreferrer">Page arXiv</a>{detail.paper.pdf_url && <> · <a href={detail.paper.pdf_url} target="_blank" rel="noreferrer">PDF</a></>}
              {" "}<button className="btn small ghost" onClick={() => onCompare(detail.paper.paper_id)}>Comparer avec un autre article</button></p>
            {gc && !gc.error && <>
              <h3>Liens dans le graphe</h3>
              {gc.shared_authors?.length ? <p className="muted">Co-auteurs : {gc.shared_authors.map((s: any) => s.author).join(", ")}</p> : null}
              {gc.related_papers?.length ? gc.related_papers.map((r: any) => (
                <div key={r.paper_id}><button className="chip link" onClick={() => setSel(r.paper_id)}>{r.paper_id}</button> {r.title} <span className="muted">({r.via.join(", ")})</span></div>)) : <p className="muted">Aucun article voisin pour l'instant.</p>}
            </>}</>}
        </div>
      </div>
    </>
  );
}
