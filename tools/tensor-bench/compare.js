#!/usr/bin/env node
'use strict';
// gpu-tensor-bench compare: decides whether a gpu_unlock "after" run PASSES against the saved "before" run.
// Usage: node tools/tensor-bench/compare.js <before.json> <after.json>
// Exit: 0 PASS, 1 FAIL, 2 bad input. Prints one line per rule plus the measured gains.
//
// PASS needs ALL of:
//   1. same GPU name
//   2. after.verdict === "UNLOCKED" (both capped/control per-GHz ratios > 0.85; benchmark computes it)
//   3. identical BF16 GEMM checksum (outputs bit-identical: the unlock changes speed only)
//   4. every control test (uncapped on GeForce) within +-CONTROL_TOLERANCE per GHz of before:
//      proves the two runs are comparable, so the capped gain is real and not a clock or driver artefact
//   5. the real-workload BF16 GEMM is faster per GHz than before by at least MIN_GEMM_GAIN
const fs = require('fs');

const CONTROL_TOLERANCE = 0.10;
const MIN_GEMM_GAIN = 0.25;
const CONTROLS = ['fp16_acc_fp16', 'int8_acc_int32', 'gemm_fp16_acc_fp16', 'gemm_fp32_plain'];

function load(file) {
  const j = JSON.parse(fs.readFileSync(file, 'utf8'));
  if (!j || !Array.isArray(j.results) || typeof j.verdict !== 'string' || typeof j.bf16_gemm_checksum !== 'string') {
    throw new Error(`${file}: not a gpu-tensor-bench result (needs results[], verdict, bf16_gemm_checksum)`);
  }
  return j;
}

function byName(run) {
  const m = new Map();
  for (const r of run.results) m.set(r.test, r);
  return m;
}

function compare(before, after) {
  const checks = [];
  const add = (ok, rule, detail) => checks.push({ ok, rule, detail });
  const b = byName(before);
  const a = byName(after);

  add(before.gpu === after.gpu, 'same GPU', `${before.gpu} / ${after.gpu}`);
  add(before.verdict === 'CAPPED', 'before run was CAPPED', before.verdict);
  add(after.verdict === 'UNLOCKED', 'after run is UNLOCKED', after.verdict);
  add(before.bf16_gemm_checksum === after.bf16_gemm_checksum, 'outputs bit-identical',
    `${before.bf16_gemm_checksum} / ${after.bf16_gemm_checksum}`);

  for (const name of CONTROLS) {
    const x = b.get(name);
    const y = a.get(name);
    if (!x || !y || !(x.tflops_per_ghz > 0) || !(y.tflops_per_ghz > 0)) {
      add(false, `control ${name} present`, 'missing or zero');
      continue;
    }
    const d = y.tflops_per_ghz / x.tflops_per_ghz - 1;
    add(Math.abs(d) <= CONTROL_TOLERANCE, `control ${name} unchanged`, `${(d * 100).toFixed(1)}% per GHz`);
  }

  const gains = [];
  for (const r of before.results) {
    if (!r.capped_on_geforce) continue;
    const y = a.get(r.test);
    if (!y) continue;
    gains.push({
      test: r.test,
      tflops_before: r.tflops,
      tflops_after: y.tflops,
      gain_pct: Math.round((y.tflops / r.tflops - 1) * 100),
      gain_per_ghz_pct: Math.round((y.tflops_per_ghz / r.tflops_per_ghz - 1) * 100),
    });
  }
  const g = gains.find((x) => x.test === 'gemm_bf16_acc_fp32');
  add(Boolean(g) && g.gain_per_ghz_pct / 100 >= MIN_GEMM_GAIN, 'BF16 GEMM faster per GHz',
    g ? `${g.gain_per_ghz_pct}% (needs >= ${MIN_GEMM_GAIN * 100}%)` : 'missing');

  return { pass: checks.every((c) => c.ok), checks, gains };
}

function main(argv) {
  if (argv.length !== 2) {
    process.stderr.write('usage: compare.js <before.json> <after.json>\n');
    return 2;
  }
  let res;
  try {
    res = compare(load(argv[0]), load(argv[1]));
  } catch (e) {
    process.stderr.write(`compare: ${e.message}\n`);
    return 2;
  }
  for (const c of res.checks) process.stdout.write(`${c.ok ? 'ok  ' : 'FAIL'} ${c.rule}: ${c.detail}\n`);
  for (const x of res.gains) {
    process.stdout.write(`gain ${x.test}: ${x.tflops_before} -> ${x.tflops_after} TFLOPS (${x.gain_pct}%, ${x.gain_per_ghz_pct}% per GHz)\n`);
  }
  process.stdout.write(res.pass ? 'RESULT: PASS\n' : 'RESULT: FAIL\n');
  return res.pass ? 0 : 1;
}

module.exports = { compare, CONTROLS, CONTROL_TOLERANCE, MIN_GEMM_GAIN };
if (require.main === module) process.exitCode = main(process.argv.slice(2));
