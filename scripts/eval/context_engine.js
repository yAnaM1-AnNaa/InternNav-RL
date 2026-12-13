/* CPU inference for the English gap-tagger. No external dependencies or network access. */
"use strict";
function makeSegmenter(bundle) {
  if (bundle.format !== "internnav-gap-tagger-v1" || bundle.kind !== "context") {
    throw new Error("模型格式不匹配");
  }
  const verbs = new Set(bundle.verbs);
  const joiners = new Set(bundle.joiners);
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const lookup = (table, word) => Object.hasOwn(table, word) ? table[word] : 1;

  function unpack(encoded) {
    const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    return new Float32Array(bytes.buffer);
  }
  const models = bundle.states.map(state =>
    Object.fromEntries(Object.entries(state).map(([key, values]) => [key, unpack(values)])));

  // Each call owns freshly unpacked weights. Merge only the five low-rank updates and the last classifier.
  const delta = bundle.delta;
  if (delta) {
    if (bundle.sha256!==delta.base || delta.rank!==4 || delta.scale!==2 || delta.updates.length!==models.length) {
      throw new Error("行动权重与原文模型不匹配");
    }
    for (const [index, model] of models.entries()) {
      const updates=delta.updates[index];
      const layers=[
        ["encoder.weight_ih_l0",97,192], ["encoder.weight_hh_l0",64,192],
        ["encoder.weight_ih_l0_reverse",97,192], ["encoder.weight_hh_l0_reverse",64,192],
        ["output.0.weight",128,64]
      ];
      for(const [key,inputs,outputs] of layers){
        const a=unpack(updates[key].A), b=unpack(updates[key].B), w=model[key];
        if(a.length!==inputs*delta.rank || b.length!==delta.rank*outputs || w.length!==inputs*outputs) {
          throw new Error("行动权重维度不匹配");
        }
        for(let j=0;j<outputs;j++) for(let i=0;i<inputs;i++){
          let value=0;
          for(let k=0;k<delta.rank;k++) value=Math.fround(value+a[i*delta.rank+k]*b[k*outputs+j]);
          w[j*inputs+i]+=delta.scale*value;
        }
      }
      for(const key of ["output.3.weight","output.3.bias"]){
        const value=unpack(updates[key]);
        if(value.length!==model[key].length)throw new Error("输出层维度不匹配");
        model[key]=value;
      }
    }
  }

  function tokenize(text) {
    if (typeof text !== "string" || !text.trim()) throw new Error("先输入一条英文导航指令");
    if (text.length > 1000) throw new Error("指令超过 1,000 个字符");
    if (/[^\x20-\x7e\r\n\t]/.test(text)) throw new Error("当前模型仅验证了英文及半角标点，请使用英文输入");
    if (text.includes("<|")) throw new Error("指令中不能包含特殊控制标记");
    const tokens = Array.from(text.matchAll(/[a-zA-Z0-9]+/g),
      (m, idx) => ({raw:m[0], word:m[0].toLowerCase(), at:m.index, end:m.index+m[0].length, idx}));
    const words = tokens.filter(t => !joiners.has(t.word));
    if (!words.length) throw new Error("找不到可识别的英文实词");
    const rows = words.map((t, j) => {
      const frag = j ? text.slice(words[j-1].end, t.at).toLowerCase() : "";
      const gap = j ? (frag.match(/[.,;!?]|\w+/g) || []).join(" ") : "<start>";
      return {
        ids:[lookup(bundle.tables.word, t.word), lookup(bundle.tables.gap, gap),
             lookup(bundle.tables.suffix, t.word.slice(-3))],
        values:[Number(/^[A-Z]/.test(t.raw)), Number(/[.!?]/.test(frag)),
                Number(j > 0 && verbs.has(t.word)), j/words.length, Number(/^\d+$/.test(t.raw))],
        start:j ? tokens[words[j-1].idx+1].at : 0,
        token:t.raw, rawIndex:t.at
      };
    });
    return rows;
  }

  function embed(item, state) {
    const x = new Float32Array(97);
    let offset = 0;
    [64, 16, 12].forEach((size, j) => {
      const weight = state["embeddings."+j+".weight"];
      const pos = size * item.ids[j];
      x.set(weight.subarray(pos, pos+size), offset);
      offset += size;
    });
    x.set(item.values, offset);
    return x;
  }

  function affine(matrix, bias, x, y) {
    let j = 0;
    for (let r=0; r<y.length; ++r) {
      let a = bias[r];
      for (let i=0; i<x.length; ++i) a += matrix[j++] * x[i];
      y[r] = a;
    }
  }

  function runGRU(state, input, output, reverse) {
    const weight = part => state["encoder."+part+"_l0"+(reverse ? "_reverse" : "")];
    const wi = weight("weight_ih"), bi = weight("bias_ih");
    const wh = weight("weight_hh"), bh = weight("bias_hh");
    const gates = new Float32Array(192), rec = new Float32Array(192), h = new Float32Array(64);
    for (let j=0; j<input.length; ++j) {
      const i = reverse ? input.length-1-j : j;
      affine(wi, bi, input[i], gates);
      affine(wh, bh, h, rec);
      for (let k=0; k<64; ++k) {
        const r = sigmoid(gates[k]+rec[k]);
        const z = sigmoid(gates[64+k]+rec[64+k]);
        const n = Math.tanh(gates[128+k]+r*rec[128+k]);
        h[k] = n + z*(h[k]-n);
      }
      output[i].set(h, reverse ? 64 : 0);
    }
  }

  // CDF of a standard normal via the error function, within about 8e-8.
  function gelu(x) {
    const a = Math.abs(x)/Math.SQRT2;
    const t = 1/(1+.3275911*a);
    const q = (((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t;
    const tail = .5*q*Math.exp(-a*a);
    return x*(x < 0 ? tail : 1-tail);
  }

  function forward(state, rows) {
    const x = rows.map(item => embed(item, state));
    const features = rows.map(() => new Float32Array(128));
    runGRU(state, x, features, false);
    runGRU(state, x, features, true);
    const h = new Float32Array(64);
    return features.slice(1).map(vec => {
      affine(state["output.0.weight"], state["output.0.bias"], vec, h);
      let sum = state["output.3.bias"][0];
      for (let k=0; k<64; ++k) sum += state["output.3.weight"][k]*gelu(h[k]);
      return sigmoid(sum);
    });
  }

  function score(text) {
    const rows = tokenize(text);
    const perModel = models.map(net => forward(net, rows));
    const probs = perModel[0].map((_, i) => perModel.reduce((s, p) => s+p[i], 0)/models.length);
    return {text, rows, probs, perModel};
  }

  function decode(record, threshold=bundle.threshold, cap=5) {
    if (!(threshold>0 && threshold<1) || !Number.isInteger(cap) || cap<0 || cap>5) {
      throw new Error("切分参数无效");
    }
    const {text, rows, probs} = record;
    const eligible = probs.map((p, i) => i+1).filter(i => probs[i-1]>=threshold);
    eligible.sort((i, j) => probs[j-1]-probs[i-1] || i-j);
    const cuts = eligible.slice(0, cap).sort((a,b) => a-b);
    const points = [0,...cuts.map(i => rows[i].start),text.length];
    const spans = points.slice(1).map((end,i) => text.slice(points[i], end));
    const commands = spans.map(s => s.trim().replace(/\s+/g, " "));
    let rejection = "";
    for (const s of commands) {
      const words = s.split(" ");
      const head = words[0].toUpperCase().replace(/[.!?]+$/, "");
      if (["NEXT","DONE","BLOCKED"].includes(head) || (head==="STOP" && words.length===1)) {
        rejection = "含有执行器保留的控制词";
      } else if (/[<>\[\]{}]/.test(s) || !s.length) {
        rejection = "含有特殊符号或空片段";
      } else if (s.length>180) {
        rejection = "单个子任务超过 180 个字符";
      }
    }
    if (commands.join(" ").length>1000) rejection = "整理后的指令超过 1,000 个字符";
    return {cuts, eligible, spans, commands, rejection};
  }
  function confidence(input, output, params) {
    if (output.rejection) return 0;
    if (!params) return null;
    let p = 1;
    const cuts = new Set(output.cuts);
    input.probs.forEach((s,i) => { p *= cuts.has(i+1) ? s : 1-s; });
    p = Math.min(1-1e-6, Math.max(1e-6, p));
    const x = params.intercept + params.slope*(Math.log(p)-Math.log1p(-p));
    return 1/(1+Math.exp(-x));
  }
  return {score, decode, confidence, threshold:bundle.threshold};
}
if (typeof module !== "undefined" && module.exports) module.exports = makeSegmenter;
