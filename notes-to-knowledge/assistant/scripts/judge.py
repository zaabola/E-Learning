"""P1-T31: LLM judge of the chat (« Test prof ») and of the cached revision sheet (« Mes cours »).

    python -m assistant.scripts.judge            # chat + sheet
    python -m assistant.scripts.judge --no-sheet

Prints a summary table, writes data/eval/judge_<date>.json. Never regenerates the course or the sheet."""

import argparse
import logging

from assistant.core.db import init_db
from assistant.core.eval import judge
from assistant.core.runtime.aio import run_sync


def _s(x) -> str:
    return "—" if x is None else (f"{x:g}" if isinstance(x, float) else str(x))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-sheet", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    init_db()
    r = run_sync(judge.run(sheet=not args.no_sheet))
    path = judge.save(r)
    print(f"\nCHAT « {r['notebook']} » (juge ≠ rédacteur)")
    print(f"{'id':<4} {'type':<10} {'fidél.':>6} {'cit.':>5} {'pert.':>5} {'page':>5} {'rerank':>7}  juge / remarque")
    for q in r["chat"]:
        if q["type"] == "hors_sujet":
            print(f"{q['id']:<4} {q['type']:<10} {'':>6} {'':>5} {'':>5} {'':>5} {_s(q['top_rerank_score']):>7}  "
                  f"refus correct : {'oui' if q['refusal_ok'] else 'NON'}")
            continue
        m = q.get("marks", {})
        print(f"{q['id']:<4} {q['type']:<10} {_s(m.get('faithfulness', {}).get('score')):>6} "
              f"{_s(m.get('citations', {}).get('score')):>5} {_s(m.get('relevance', {}).get('score')):>5} "
              f"{'oui' if q['good_page_cited'] else 'NON':>5} {_s(q['top_rerank_score']):>7}  "
              f"{(q.get('judge_model') or '').split('/')[-1]} {q.get('judge_error', '')}")
    s = r["summary"]
    print(f"\nMoyennes {s['averages']} · bonne page citée {s['good_page_cited']} · refus hors sujet {s['refusal_ok']}"
          f" · échecs du juge {s['judge_failed']}")
    t = r["threshold"]
    print(f"Seuil « pas trouvé » : actuel {t['current']} · plus bas score normal {t.get('min_normal')} · plus haut "
          f"hors sujet {t.get('max_off_topic')} · PROPOSÉ {t['value']} ({t['note']}) — config.yaml non modifié")
    if "sheet" in r:
        print(f"\nFICHE « Mes cours » (en cache, {r['sheet'].get('created_at', '—')}) : {s.get('sheet')}")
        for p in r["sheet"]["points"]:
            if p.get("verdict") != "supported":
                print(f"  {p.get('verdict', 'échec'):<9} {p['chapter'][:30]:<30} {p['point'][:90]} — "
                      f"{p.get('reason', p.get('judge_error', ''))[:80]}")
    print(f"\nRésultats : {path}")


if __name__ == "__main__":
    main()
