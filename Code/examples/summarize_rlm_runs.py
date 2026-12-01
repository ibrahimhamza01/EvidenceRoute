"""Print the headline numbers of finished RLM runs: python Code/examples/summarize_rlm_runs.py ID [ID...]"""

import json, sys
for run in sys.argv[1:]:
    try:
        r = json.load(open(f".rlm-runs/{run}/report.json"))
    except OSError:
        print(f"{run}: no report"); continue
    v = r.get("verification") or {}
    fp = r.get("first_pass") or {}
    print(f"{run}: coverage={r['coverage_status']} reasons={r['coverage_reasons']} verification_status={r['verification_status']}\n"
          f"  verification={v.get('status')} supported={v.get('supported')} partial={v.get('partial')} unsupported={v.get('unsupported')} "
          f"unchecked={v.get('unchecked')} numbers_unmatched={v.get('numbers_unmatched')} novelty_checks={len(r.get('novelty_checks') or [])} "
          f"({', '.join(sorted({c['outcome'] for c in r.get('novelty_checks') or []}))})\n"
          f"  timing={r.get('timing')}\n"
          f"  first_pass tasks={fp.get('tasks')} passages={fp.get('passages')} reduced={fp.get('reduced')} fits={fp.get('fits')} "
          f"attempts={r['provider_attempts']} tokens={r['total_tokens']} cost=${r['approximate_cost_usd']} latency={r['latency_seconds']:.0f}s")
