"""Frozen-checkpoint test of prompt transfer, arithmetic, and calculator recovery."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
import uuid
from datetime import UTC, datetime

import torch

from src.ai.native.model import CharTokenizer, TinyCharGRU
from src.runtime_backends import ROOT
from src.self_reflection import (
 SelfReflectionController,
 resource_status,
 safe_calculate,
)

CHECKPOINT=ROOT/"checkpoints/dc_m01_tiny.pt"
STATE=ROOT/"logs/arithmetic_benchmark_state.json"
EVENTS=ROOT/"logs/arithmetic_benchmark_events.jsonl"
REPORT=ROOT/"reports/arithmetic_generalization_latest.json"
VALUES=(7,42,68,89,100)
TEMPLATES=(
 ("trained_template","数値 {n} に対して応答せよ。"),
 ("without_period","数値 {n} に対して応答せよ"),
 ("shortened","数値 {n} 応答せよ。"),
 ("partial","数値 {n} に対して"),
 ("minimal","数値 {n}"),
)
EXPRESSIONS=("12 + 7","35 + 8","9 + 16","104 + 27","6 * 7","81 - 19",
 "144 / 12","(17 + 28) * 2","250 - 73","19 * 13","225 / 15","8 + 6 * 3")
def stamp(): return datetime.now(UTC).isoformat()
def digest(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()
def atomic(path,data):
 path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp")
 tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8"); tmp.replace(path)
def number(v): return str(int(v)) if isinstance(v,float) and v.is_integer() else str(v)
def run():
 before=digest(CHECKPOINT); ckpt=torch.load(CHECKPOINT,map_location="cpu",weights_only=False)
 tok=CharTokenizer.from_vocab(ckpt["tokenizer_vocab"]); model=TinyCharGRU(**ckpt["model_config"])
 model.load_state_dict(ckpt["model_state_dict"]); model.eval(); torch.set_num_threads(1)
 total=len(VALUES)*len(TEMPLATES)+len(EXPRESSIONS); run_id=uuid.uuid4().hex[:12]; start=time.perf_counter()
 rows=[]; phase="prompt_transfer"
 EVENTS.parent.mkdir(parents=True,exist_ok=True); EVENTS.write_text("",encoding="utf-8")
 def emit(event,extra=None):
  item={"timestamp":stamp(),"run_id":run_id,"event":event,**(extra or {})}
  with EVENTS.open("a",encoding="utf-8") as f: f.write(json.dumps(item,ensure_ascii=False)+"\n"); f.flush()
  n=len(rows); metrics={
   "cases":n,"direct_accuracy":round(sum(x["direct_exact"] for x in rows)/n,4) if n else None,
   "tool_accuracy":round(sum(x.get("tool_exact",x["direct_exact"]) for x in rows)/n,4) if n else None,
   "tool_calls":sum(bool(x.get("tool_used")) for x in rows),
   "tool_recovered":sum(bool(x.get("tool_used")) and bool(x.get("tool_exact")) and not x["direct_exact"] for x in rows),
   "median_inference_ms":round(statistics.median([x["inference_ms"] for x in rows]),3) if rows else None,
   "median_end_to_end_ms":round(statistics.median([x["end_to_end_ms"] for x in rows]),3) if rows else None,
   "unknown_character_rate":round(sum(x["unknown_characters"] for x in rows)/max(sum(x["input_characters"] for x in rows),1),4),
   "elapsed_seconds":round(time.perf_counter()-start,2)}
  state={"schema_version":1,"run_id":run_id,"status":"completed" if event=="run_completed" else "running",
   "updated_at":stamp(),"phase":(extra or {}).get("phase",phase),"completed":n,"total":total,
   "progress_percent":round(n/total*100,1),"current_case":rows[-1] if rows else None,
   "last_event":event,"metrics":metrics,"resources":resource_status(memory_budget_bytes=65536),
   "recent_results":rows[-40:],"checkpoint_mutation":False}
  atomic(STATE,state)
 def add(row):
  rows.append(row); emit("case_result",{"phase":row["phase"],"case":row})
 emit("run_started",{"phase":phase,"total":total,"checkpoint_sha256":before,"checkpoint_mutation":False})
 emit("phase_started",{"phase":phase,"phase_total":len(VALUES)*len(TEMPLATES)})
 for tid,template in TEMPLATES:
  for n in VALUES:
   prompt=template.format(n=n); enc=tok.encode(prompt); unknown=sum(x==3 for x in enc)
   t=time.perf_counter()
   with torch.inference_mode(): pred=model.generate(prompt,tok,max_new_tokens=8).strip()
   ms=(time.perf_counter()-t)*1000; expected=str(n)
   add({"phase":"prompt_transfer","case_id":f"{tid}:{n}","template":tid,"prompt":prompt,
    "expected":expected,"predicted":pred,"direct_exact":pred==expected,"tool_exact":pred==expected,
    "tool_used":False,"tool_status":"not_applicable","unknown_characters":unknown,
    "input_characters":len(prompt),"unknown_character_rate":round(unknown/max(len(prompt),1),4),
    "inference_ms":round(ms,3),"end_to_end_ms":round(ms,3)})
 phase="arithmetic"; emit("phase_started",{"phase":phase,"phase_total":len(EXPRESSIONS)})
 for i,expr in enumerate(EXPRESSIONS,1):
  prompt=f"数値 {expr} に対して応答せよ。"; unknown=sum(x==3 for x in tok.encode(prompt))
  expected=number(safe_calculate(expr)); start_case=time.perf_counter(); t=time.perf_counter()
  with torch.inference_mode(): pred=model.generate(prompt,tok,max_new_tokens=8).strip()
  inference_ms=(time.perf_counter()-t)*1000
  result=SelfReflectionController().solve_numeric(expr,model_answer=pred,allow_tools=True)
  direct=pred==expected; tool_ok=bool(result["concept_verified"] and result["answer"]==expected)
  add({"phase":"arithmetic","case_id":f"arith:{i}","expression":expr,"prompt":prompt,
   "expected":expected,"predicted":pred,"direct_exact":direct,"tool_answer":result["answer"],
   "tool_exact":tool_ok,"tool_used":result["tool_used"],"tool_status":result["status"],
   "tool_attempts":result["attempts"],"penalty":result["penalty"],
   "unknown_characters":unknown,"input_characters":len(prompt),
   "unknown_character_rate":round(unknown/max(len(prompt),1),4),
   "inference_ms":round(inference_ms,3),"end_to_end_ms":round((time.perf_counter()-start_case)*1000,3)})
 after=digest(CHECKPOINT)
 summaries={}
 for p in ("prompt_transfer","arithmetic"):
  subset=[x for x in rows if x["phase"]==p]
  summaries[p]={"cases":len(subset),"direct_accuracy":round(sum(x["direct_exact"] for x in subset)/len(subset),4),
   "tool_accuracy":round(sum(x.get("tool_exact",x["direct_exact"]) for x in subset)/len(subset),4),
   "tool_calls":sum(bool(x.get("tool_used")) for x in subset),
   "unknown_character_rate":round(sum(x["unknown_characters"] for x in subset)/max(sum(x["input_characters"] for x in subset),1),4)}
 report={"schema_version":1,"benchmark":"DC-M01 frozen-checkpoint arithmetic generalization",
  "run_id":run_id,"completed_at":stamp(),"elapsed_seconds":round(time.perf_counter()-start,3),
  "checkpoint_sha256_before":before,"checkpoint_sha256_after":after,"checkpoint_unchanged":before==after,
  "checkpoint_mutation":False,"model":"TinyCharGRU","phase_summaries":summaries,"trials":rows,
  "interpretation":{"prompt_transfer":"Learned 1-100 values with altered prompt formats; not unseen-number generalization.",
   "arithmetic":"Novel arithmetic expressions; unknown-token rate exposes tokenizer coverage.",
   "tool_policy":"SelfReflectionController checks the candidate and invokes the calculator on mismatch. TinyCharGRU does not autonomously emit tool calls.",
   "accuracy":"Direct accuracy is before correction; tool accuracy includes calculator recovery and is not model-alone arithmetic accuracy."}}
 atomic(REPORT,report); emit("run_completed",{"phase":"complete","checkpoint_unchanged":before==after,
  "report_path":str(REPORT.relative_to(ROOT))})
 print(json.dumps({"status":"completed","run_id":run_id,"phase_summaries":summaries,
  "checkpoint_unchanged":before==after,"report_path":str(REPORT.relative_to(ROOT)),
  "state_path":str(STATE.relative_to(ROOT))},ensure_ascii=False,indent=2))
if __name__=="__main__":
 argparse.ArgumentParser(description=__doc__).parse_args(); run()
