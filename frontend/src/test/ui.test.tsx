import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi, afterEach } from "vitest";
import { ErrorBox, fmt, labelFr, labelTone, pct } from "../components/ui";
import { ApiError, api } from "../api";

afterEach(() => vi.unstubAllGlobals());

describe("formatage", () => {
  it("affiche un tiret quand la valeur est absente (jamais 0)", () => {
    expect(pct(null)).toBe("—");
    expect(fmt(undefined)).toBe("—");
    expect(pct(0)).toBe("0 %");
  });
  it("arrondit les pourcentages et les décimales", () => {
    expect(pct(0.834)).toBe("83 %");
    expect(fmt(0.8333, 2)).toBe("0.83");
  });
  it("associe chaque label de contradiction à une couleur et une traduction", () => {
    expect(labelTone("CONTRADICTORY")).toBe("red");
    expect(labelTone("CONVERGENT")).toBe("green");
    expect(labelTone("INSUFFICIENT_EVIDENCE")).toBe("amber");
    expect(Object.keys(labelFr)).toHaveLength(4);
  });
});

describe("ErrorBox", () => {
  it("ne rend rien sans erreur", () => {
    const { container } = render(<ErrorBox error={null} />);
    expect(container.innerHTML).toBe("");
  });
  it("indique quoi faire quand le modèle est absent", () => {
    render(<ErrorBox error={new ApiError(503, "model_missing", "Modèle absent")} />);
    expect(screen.getByRole("alert").textContent).toMatch(/Installez le modèle/);
  });
  it("indique de démarrer Ollama quand le LLM est injoignable", () => {
    render(<ErrorBox error={new ApiError(503, "llm_unavailable", "Ollama injoignable")} />);
    expect(screen.getByRole("alert").textContent).toMatch(/ollama serve/);
  });
});

describe("client API", () => {
  it("transforme une panne réseau en erreur lisible", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fail")));
    await expect(api.health()).rejects.toMatchObject({ code: "network", status: 0 });
  });
  it("transmet code, message et identifiant de requête du serveur", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: false, status: 422, json: async () => ({ error: "validation", message: "trop court", request_id: "r1" }) }));
    await expect(api.ask("a", "vector_rag")).rejects.toMatchObject({ status: 422, code: "validation", message: "trop court", requestId: "r1" });
  });
  it("envoie la configuration choisie à /ask", async () => {
    const f = vi.fn().mockResolvedValue({ ok: true, status: 200, json: async () => ({}) });
    vi.stubGlobal("fetch", f);
    await api.ask("question test", "graph_rag", 5);
    expect(f.mock.calls[0][0]).toContain("/ask");
    expect(JSON.parse(f.mock.calls[0][1].body)).toMatchObject({ question: "question test", config: "graph_rag", top_k: 5 });
  });
});
