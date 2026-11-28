"""Recompute all outcomes from real responses; compare both models and pilot."""
from collections import Counter
import io
import json
from pathlib import Path
import statistics

from harness import run_llm_study as h
from run_v3_study import MODELS, label_for

ROOT=Path(__file__).resolve().parent


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def aggregate(rows,calls=None):
    turns=[t for r in rows for t in r['turns']]
    probes=[p for r in rows for p in r['probes']]
    out={'runs':len(rows),'turns':len(turns),'probes':len(probes),
         'correct':sum(p['correct'] for p in probes),
         'probe_accuracy':sum(p['correct'] for p in probes)/len(probes),
         'maintenance_input_tokens':sum(t['in'] for t in turns),
         'maintenance_output_tokens':sum(t['out'] for t in turns)}
    attempts=[a for t in turns for a in t.get('attempts',[])]
    if attempts:
        out.update(valid_final_patches=sum(t['valid'] for t in turns),
                   final_patch_validity=sum(t['valid'] for t in turns)/len(turns),
                   first_attempt_validity=sum(t['attempts'][0]['valid'] for t in turns)/len(turns),
                   attempts=len(attempts),repair_calls=len(attempts)-len(turns),
                   self_check_agreement=sum(a['valid']==a['self_check_pass'] for a in attempts)/len(attempts),
                   false_pass=sum(a['self_check_pass'] and not a['valid'] for a in attempts),
                   violations=dict(Counter(c for a in attempts for c in a['codes'])),
                   advisories=dict(Counter(c for a in attempts for c in a.get('advisory',[]))))
        for key in ('kv_recall','value_recall'):
            values=[t[key] for t in turns if t.get(key) is not None]
            final=[r['turns'][-1].get(key) for r in rows if r['turns'][-1].get(key) is not None]
            if values:out['mean_'+key]=statistics.mean(values)
            if final:out['final_mean_'+key]=statistics.mean(final)
    if calls is not None:
        out.update(api_calls=len(calls),total_input_tokens=sum(c['prompt_tokens'] for c in calls),
                   total_output_tokens=sum(c['completion_tokens'] for c in calls),
                   finish_reasons=dict(Counter(c['finish_reason'] for c in calls)),
                   truncated_calls=sum(c['finish_reason']=='length' for c in calls))
    return out


def rescore(rows,scenarios):
    totals={}
    for condition in h.CONDITIONS:
        scored=[]
        for row in rows:
            if row['condition']!=condition:continue
            gold=scenarios[row['scenario']].probes
            assert len(gold)==len(row['probes'])
            for p,g in zip(row['probes'],gold):
                assert p['q']==g.question and p['after']==g.after_turn
                scored.append(h.score(p['answer'],g.expected))
        totals[condition]={'correct':sum(scored),'probes':len(scored),'accuracy':sum(scored)/len(scored)}
    return totals


def main():
    rows=read_lines(ROOT/'results/llm_study.jsonl')
    scs={p.stem:h.parse_scenario(p.read_text(encoding='utf-8'),p.stem) for p in (ROOT/'scenarios').glob('*.ctx')}
    expected={(m,s,c,n) for m in MODELS for s in scs for c in h.CONDITIONS for n in (1,2,3)}
    assert len(rows)==90 and {(r['model'],r['scenario'],r['condition'],r['run']) for r in rows}==expected
    groups={}
    for row in rows:
        label=label_for(row['model'],row['scenario'],row['condition'],row['run'])
        calls=read_lines(ROOT/'logs/transcripts'/f'{label}.jsonl')
        assert len(calls)==row['api_calls'] and [c['call'] for c in calls]==list(range(1,len(calls)+1))
        assert all(c['model']==row['model'] and c['seed']==row['seed'] and c['max_tokens']==4096 for c in calls)
        assert all(c['prompt_tokens']>0 and c['completion_tokens']>0 for c in calls)
        index=0
        def replay(messages):
            nonlocal index
            c=calls[index];index+=1
            assert c['messages']==messages, f'{label}: request differs at call {index}'
            h.LAST_FINISH['reason']=c['finish_reason']
            return c['response'],c['prompt_tokens'],c['completion_tokens']
        output=io.StringIO()
        h.run(scs[row['scenario']],row['condition'],replay,output)
        recomputed=json.loads(output.getvalue())
        assert index==len(calls) and all(row[k]==v for k,v in recomputed.items()),label
        assert len(row['turns'])==20 and len(row['probes'])==len(scs[row['scenario']].probes)
        group=groups.setdefault((row['model'],row['condition']),{'rows':[],'calls':[]})
        group['rows'].append(row);group['calls'].extend(calls)
    table=[]
    for model in MODELS:
        for condition in h.CONDITIONS:
            group=groups[(model,condition)]
            item={'model':model,'condition':condition,**aggregate(group['rows'],group['calls'])}
            item['by_scenario']={s:aggregate([r for r in group['rows'] if r['scenario']==s]) for s in scs}
            item['by_seed']={str(n):aggregate([r for r in group['rows'] if r['run']==n]) for n in (1,2,3)}
            table.append(item)
    pilot=read_lines(ROOT/'comparison/pilot_llm_study.jsonl')
    oldscs={p.stem:h.parse_scenario(p.read_text(encoding='utf-8'),p.stem) for p in (ROOT/'comparison/pilot_scenarios').glob('*.ctx')}
    assert all([t.user for t in scs[s].turns]==[t.user for t in oldscs[s].turns] for s in scs)
    cross={'pilot_with_pilot_oracles':rescore(pilot,oldscs),'pilot_with_v3_oracles':rescore(pilot,scs)}
    for model in MODELS:
        subset=[r for r in rows if r['model']==model]
        cross[model+'_v3_with_pilot_oracles']=rescore(subset,oldscs)
        cross[model+'_v3_with_v3_oracles']=rescore(subset,scs)
    summary={'runs':90,'turns':sum(len(r['turns']) for r in rows),'probes':sum(len(r['probes']) for r in rows),
             'models':MODELS,'temperature':0.2,'max_tokens':4096,'seeds':[1001,1002,1003],
             'conditions':table,'validation':{'exact_response_replay':True,'exact_request_replay':True,'complete_design':True},
             'oracle_cross_comparison':cross}
    dump(ROOT/'results/summary.json',summary)
    dump(ROOT/'results/pilot_comparison.json',cross)
    def pct(x):return f'{100*x:.1f} %'.replace('.',',')
    text=['ContextMLDS v3 – echte Modellstudie, 25.11.2026','',
          '90 vollständige Durchläufe, 1.800 Dialogschritte, 780 Prüffragen.',
          'Je Modell: drei Szenarien, fünf Bedingungen, drei Wiederholungen.',
          'Temperatur 0,2; Seeds 1001–1003; maximal 4.096 Ausgabe-Token je Anfrage.',
          'Alle Anfragen, Antworten und Messwerte wurden exakt durch das v3-Harness nachgespielt.','',
          'Modell | Bedingung | korrekte Prüffragen | Quote | gültige finale Patches | finale KV-/Wert-Abdeckung',
          '-------|-----------|--------------------|-------|------------------------|-------------------------']
    for g in table:
        valid=f"{g['valid_final_patches']}/180 ({pct(g['final_patch_validity'])})" if 'valid_final_patches' in g else 'nicht erhoben'
        recall=f"{pct(g['final_mean_kv_recall'])} / {pct(g['final_mean_value_recall'])}" if 'final_mean_kv_recall' in g else 'nicht erhoben'
        text.append(f"{g['model']} | {g['condition']} | {g['correct']}/78 | {pct(g['probe_accuracy'])} | {valid} | {recall}")
    text+=['','Vergleich zum Pilotlauf (gleiche gespeicherte alte Antworten):',
           'Bedingung | Pilot mit alten Prüfmustern | Pilot mit v3-Prüfmustern | neuer Mini-Lauf mit v3-Prüfmustern']
    for c in h.CONDITIONS:
        text.append(c+' | '+' | '.join(f"{cross[k][c]['correct']}/78 ({pct(cross[k][c]['accuracy'])})" for k in
                    ('pilot_with_pilot_oracles','pilot_with_v3_oracles','gpt-4o-mini_v3_with_v3_oracles')))
    text+=['','Tokenverbrauch inklusive Prüffragen und Reparaturen (keine API-Abrechnung):']
    for g in table:
        text.append(f"{g['model']} / {g['condition']}: {g['total_input_tokens']} Eingabe-, {g['total_output_tokens']} Ausgabe-Token; "
                    f"{g['api_calls']} Aufrufe; {g['truncated_calls']} Antworten mit finish_reason=length.")
    text+=['','Einordnung und Grenzen:',
           'Die Regeln und Bewertung von v3 wurden nach Kenntnis der Mini-Pilotantworten geändert.',
           'Der neue GPT-4o-Lauf prüft die Übertragbarkeit auf ein zweites Modell derselben Modellfamilie.',
           'Er ist keine Prüfung an neuen Szenarien oder an einer unabhängigen Modellfamilie.',
           'Die Cross-Auswertung trennt geänderte Prüfmuster von geänderten Antworten.',
           'Parser, Standardwerte, Prompts, Profile und Reparaturprotokoll wurden gemeinsam geändert:',
           'Ein Gesamtunterschied kann nicht kausal einer einzelnen Änderung zugeordnet werden.',
           'Die formale Patch-Gültigkeit ist wegen des toleranteren Parsers nicht direkt mit dem Pilot vergleichbar.',
           'Regex-Treffer sind keine menschliche Qualitätsbewertung. KV-/Wert-Abdeckung verwendet normalisierte',
           'exakte Zeichenketten; semantisch gleichwertige Formulierungen können als fehlend gezählt werden.',
           'Drei Seeds und drei handgeschriebene Szenarien liefern deskriptive Pilotbefunde, keinen allgemeinen',
           'Überlegenheitsnachweis. Ein Seed garantiert keine deterministischen API-Antworten.','',
           'Dateien: results/llm_study.jsonl (beide Modelle), results/llm_study_gpt-4o-mini.jsonl,',
           'results/llm_study_gpt-4o.jsonl; Rohprotokolle unter logs/transcripts/.',
           'Methodik und Reproduktion: STUDIENPROTOKOLL.txt. API-Schlüssel sind nicht enthalten.']
    (ROOT/'ERGEBNISSE.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps({'validated_runs':90,'table':[{k:g.get(k) for k in ('model','condition','correct','probe_accuracy','final_patch_validity','final_mean_kv_recall','final_mean_value_recall','truncated_calls')} for g in table]},indent=2))


if __name__=='__main__':main()
