// Test de bout en bout dans un VRAI navigateur (Chrome headless) contre l'API réelle.
// Usage : BASE_URL=http://127.0.0.1:8765 CHROME=/usr/bin/google-chrome node e2e/e2e.mjs
import puppeteer from "puppeteer-core";
import fs from "node:fs";

const BASE = process.env.BASE_URL ?? "http://127.0.0.1:8765";
const SHOTS = process.env.SHOTS ?? "";
let failures = 0;
const ok = (c, msg) => { console.log(`${c ? "PASS" : "FAIL"}  ${msg}`); if (!c) failures++; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? "/usr/bin/google-chrome", headless: "new",
  args: ["--no-sandbox", "--disable-gpu", "--window-size=1400,1000"] });
const page = await browser.newPage();
await page.setViewport({ width: 1400, height: 1000 });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
const shot = async (n) => { if (SHOTS) await page.screenshot({ path: `${SHOTS}/${n}.png`, fullPage: true }); };
const tab = async (label) => { const [b] = await page.$$(`xpath/.//nav//button[normalize-space()="${label}"]`); await b.click(); await sleep(400); };
const text = () => page.evaluate(() => document.body.innerText);
const waitText = async (t, ms = 15000) => { const s = Date.now(); while (Date.now() - s < ms) { if ((await text()).includes(t)) return true; await sleep(200); } return false; };
const click = async (xp) => { const [e] = await page.$$(`xpath/${xp}`); if (!e) throw new Error("introuvable: " + xp); await e.click(); };

await page.goto(BASE, { waitUntil: "networkidle0" });
ok((await text()).includes("Poser une question de recherche"), "page d'accueil chargée");

// --- Recherche (config 4) ---
await page.type("#q", "How does dense retrieval improve open domain question answering?");
await click('.//button[contains(., "Lancer la recherche")]');
ok(await waitText("Articles utilisés"), "réponse affichée avec les articles utilisés");
let t = await text();
ok(t.includes("Soutenue") && t.includes("ancrage"), "notes de vérification et taux d'ancrage visibles");
ok((await page.$$(".claim")).length >= 1, "phrases vérifiées rendues");
ok((await page.$$("button.cite")).length >= 1, "citations cliquables");
ok((await page.$$('[data-testid="graph"] canvas')).length >= 1, "carte de provenance (canvas Cytoscape) rendue");
await shot("1_recherche");

// --- question hors périmètre ---
await page.$eval("#q", (e) => (e.value = ""));
await page.type("#q", "What is the best pizza recipe in Naples?");
await click('.//button[contains(., "Lancer la recherche")]');
ok(await waitText("Pas de réponse fiable"), "non-réponse honnête pour une question hors périmètre");
await shot("2_hors_perimetre");

// --- configuration 1 : pas de vérification ---
await click('.//button[contains(@class,"cfg")][contains(., "Vector RAG")]');
await page.$eval("#q", (e) => (e.value = ""));
await page.type("#q", "How does dense retrieval improve open domain question answering?");
await click('.//button[contains(., "Lancer la recherche")]');
ok(await waitText("ne vérifie pas les phrases"), "configuration 1 : pas de vérificateur, signalé");

// --- ouvrir un article depuis une citation ---
await tab("Recherche");
await tab("Corpus");
ok(await waitText("Titre, résumé ou auteur"), "onglet Corpus");
await page.select("#cc", "cs.IR");
await sleep(500);
t = await text();
ok(t.includes("5 articles"), "filtre par catégorie cs.IR -> 5 articles");
await click('.//button[contains(@class,"chip link")][contains(., "2401.00006")]');
ok(await waitText("XYZNET: a compact neural ranker"), "fiche d'un article");
await shot("3_corpus");

// --- graphe ---
await tab("Graphe");
ok(await waitText("Graphe de connaissances"), "onglet Graphe");
await sleep(800);
ok((await page.$$('[data-testid="graph"] canvas')).length >= 1, "graphe du corpus rendu");
await shot("4_graphe");

// --- contradictions ---
await tab("Contradictions");
await sleep(600);
await page.select("#pa", "2401.00001");
await page.select("#pb", "2401.00003");
await click('.//button[normalize-space()="Comparer"]');
ok(await waitText("Contradictoire"), "paire contradictoire détectée");
t = await text();
ok(t.includes("Affirmation") && t.includes("Preuve") && t.includes("vérifiées"), "affirmations, preuves et statut affichés");
await shot("5_contradictions");

// --- exécutions ---
await tab("Exécutions");
ok(await waitText("Exécutions et traçabilité"), "onglet Exécutions");
await sleep(600);
const summaries = await page.$$(".timeline details summary");
ok(summaries.length >= 4, `chronologie de trace (${summaries.length} événements)`);
await summaries[1].click();
await shot("6_trace");

// --- évaluation ---
await tab("Évaluation");
ok(await waitText("Comparaison des quatre configurations"), "onglet Évaluation");
await page.click("#rp"); await page.keyboard.down("Control"); await page.keyboard.press("a"); await page.keyboard.up("Control"); await page.keyboard.type("1");
await click('.//button[contains(., "Lancer l\'évaluation")]');
ok(await waitText("Tableau complet", 40000), "résultats d'évaluation affichés après exécution");
t = await text();
ok(t.includes("Agentic GraphRAG") && t.includes("Exporter CSV"), "comparaison des 4 configurations + export");
await shot("7_evaluation");

// --- système ---
await tab("Système");
ok(await waitText("connecté"), "état des services");
await shot("8_systeme");

ok(errors.filter((e) => !e.includes("favicon")).length === 0, "aucune erreur console / page" + (errors.length ? ` : ${errors.slice(0, 3).join(" | ")}` : ""));
await browser.close();
console.log(failures === 0 ? "\nE2E OK" : `\nE2E ÉCHEC (${failures})`);
process.exit(failures ? 1 : 0);
