"use strict";
(() => {
const $ = id => document.getElementById(id);
window.addEventListener("error", event => {
  $("scriptError").hidden = false;
  $("scriptError").textContent = event.message;
});
const {methods, data, standalone} = JSON.parse($("dataset").textContent);
$("dataset").remove();
const ids = Object.keys(methods);
const query = new URLSearchParams(location.hash.slice(1));
const same = (a,b) => a.length === b.length && a.every((q,i) => q === b[i]);
const node = (tag,value,cls) => {
  const elem = document.createElement(tag);
  if (value !== undefined) elem.textContent = value;
  if (cls) elem.className = cls;
  return elem;
};
const option = (id,key,label) => $(id).add(new Option(label,key));
const signed = (x,digits) => (x>0?"+":"")+x.toFixed(digits);
const num = n => n.toLocaleString("en-US");
const idsAt = () => [$("left").value,$("right").value].map(k=>ids.indexOf(k));
const chosen = (r,k) => ($("free").checked && r[4][k][2]) || r[4][k][1];
const hit = (r,k) => same(chosen(r,k),r[3]);
const mean = (r,k) => r[4][k][0]/Math.max(r[2].length-1,1);
const status = (r,x,y) => {
  const a = hit(r,x), b = hit(r,y);
  return {gained:!a&&b, lost:a&&!b, discordant:a&&!b&&mean(r,y)<mean(r,x),
          shared:!a&&!b,cap:r[3].length>5,format:!r[4][y][3],all:true};
};
const error = (r,k) => mean(r,k);
let records = [], list = [], index = 0, sameRoute = "";
for (const elt of ["left","right"]) ids.forEach(k=>option(elt,k,methods[k]));
$("left").value = ids.includes(query.get("a"))?query.get("a"):"frozen";
$("right").value = ids.includes(query.get("b"))?query.get("b"):"lora";
if (Object.hasOwn(data,query.get("panel"))) $("panel").value = query.get("panel");

function refresh() {
  const key = $("panel").value;
  const full = data[key];
  const [a,b] = idsAt();
  const open = $("free").checked;
  $("filter").querySelector('[value="format"]').disabled = open;
  if (open && $("filter").value === "format") $("filter").value = "all";
  records = full.rows.filter(r=>!$("distinct").checked || r[6]);
  const scenarios = new Set(records.map(r=>r[0].split("/")[0]));
  const paths = new Set(records.map(r=>r[0].split("/")[0]+"/"+r[1]));
  $("scope").textContent = num(records.length)+" 条指令 · "+num(paths.size)+" 条路线 · "+scenarios.size+" 个场景"+
    (key==="val_seen"?" · 另有 4 条缺少一致参考，未评分":"");
  const allGaps = records.reduce((n,r)=>n+r[2].length-1,0);
  const board = ids.map((key,k)=>{
    let nll=0, wins=0;
    for(const r of records) { nll+=r[4][k][0]; wins+=Number(hit(r,k)); }
    return {k,name:methods[key],wins,pct:wins*100/records.length,bce:nll/allGaps};
  });
  const left = board[a], right = board[b];
  $("leader").replaceChildren();
  for (const m of board.sort((l,r)=>r.wins-l.wins||l.bce-r.bce)) {
    const role = m.k===a?"a":m.k===b?"b":"";
    const tr = node("tr",undefined,role);
    const cell = node("td"), marker = node("span",undefined,"mini"), meter = node("span");
    meter.style.width = m.pct+"%";
    marker.append(meter);
    cell.append(marker,m.pct.toFixed(2)+"%");
    tr.append(node("td",(role?role.toUpperCase()+" · ":"")+m.name),cell,node("td",num(m.wins)),node("td",m.bce.toFixed(5)));
    tr.dataset.method=ids[m.k];
    $("leader").append(tr);
  }
  $("rule").textContent = (open?"放宽上限后只比较文本，未改变导航执行。":"每条最多六段，超长参考仍留在分母。")+
    "共 "+num(allGaps)+" 个间隙。";
  $("diff").textContent = signed(right.pct-left.pct,2);
  $("net").textContent = "答对条数净变化 "+signed(right.wins-left.wins,0);
  $("loss").textContent = signed(right.bce-left.bce,5);
  const totals={gained:0,lost:0,discordant:0};
  for (const r of records) {
    const s = status(r,a,b);
    for (const k of Object.keys(totals)) totals[k] += Number(s[k]);
  }
  const changed=totals.gained+totals.lost;
  $("gainbar").style.width = (changed?100*totals.gained/changed:0)+"%";
  $("losebar").style.width = (changed?100*totals.lost/changed:0)+"%";
  $("explain").textContent = "B 把 "+totals.gained+" 条从错改对，把 "+totals.lost+" 条从对改错。共 "+num(records.length-changed)+" 条对错不变。";
  const labels = {gained:"改对",lost:"改错",discordant:"损失下降却改错"};
  for (const el of $("quick").children) {
    el.textContent = labels[el.dataset.which]+" · "+totals[el.dataset.which];
    el.disabled = !totals[el.dataset.which];
  }
  const last=$("scene").value;
  $("scene").replaceChildren();
  option("scene","","全部场景");
  Array.from(scenarios).sort().forEach(s=>option("scene",s,s));
  if(scenarios.has(last)) $("scene").value=last;
  filter();
}
function filter(target) {
  const [a,b]=idsAt(), text=$("find").value.trim().toLowerCase();
  const which=$("filter").value, scene=$("scene").value;
  const sort=$("order").value;
  for(const el of $("quick").children) el.setAttribute("aria-pressed",String(el.dataset.which===which));
  const exactId=text.includes("/") && records.some(r=>r[0].toLowerCase()===text);
  list=records.filter(r=>{
    if(exactId && r[0].toLowerCase()!==text) return false;
    if(scene && r[0].split("/")[0]!==scene) return false;
    if(sameRoute && (r[0].split("/")[0]+"/"+r[1])!==sameRoute) return false;
    if(text && !(r[0]+" "+r[1]+" "+r[2].join("")).toLowerCase().includes(text)) return false;
    return status(r,a,b)[which];
  });
  const delta = r=>mean(r,b)-mean(r,a);
  if(sort!=="id") list.sort((l,r)=>sort==="error"?error(r,b)-error(l,b):sort==="improve"?delta(l)-delta(r):delta(r)-delta(l));
  index = target?Math.max(0,list.findIndex(r=>r[0]===target)):0;
  draw();
}
function showParts(r,cuts,label,detail,k,cls) {
  const item=node("div",undefined,"clauses "+cls);
  const name=node("div"),body=node("div",undefined,"parts"),stats=node("div");
  name.append(node("strong",label),node("small",detail));
  body.lang="en";
  let current="";
  let step=0;
  for (let i=0;i<r[2].length;i++) {
    if(!i || cuts.includes(i)){
      if(current) body.append(node("span",current,"part"));
      current="";
      body.append(node("em",++step,i&&!r[3].includes(i)?"add":""));
    }else if(r[3].includes(i)){
      body.append(node("span",current,"part"));
      current="";
      const mark=node("span","│","miss");
      mark.title="缺少参考切点";
      body.append(mark);
    }
    current+=r[2][i];
  }
  if(current) body.append(node("span",current,"part"));
  if(k===null) stats.append(node("span",(cuts.length+1)+" 段"));
  else {
    const good=hit(r,k);
    stats.append(node("b",good?"切分一致":"切分不同",good?"ok":"bad"),node("small","BCE "+mean(r,k).toFixed(5)));
    if(!$("free").checked && !r[4][k][3]) stats.append(node("small","执行格式未通过","bad"));
  }
  item.append(name,body,stats);
  $("clauses").append(item);
}
function decoded(r) {
  const bytes=Uint8Array.from(atob(r[5]), c=>c.charCodeAt(0));
  const view=new DataView(bytes.buffer), g=r[2].length-1;
  return ids.map((_,k)=>Array.from({length:g},(_,i)=>view.getFloat32(4*(k*g+i),true)));
}
function draw() {
  const r=list[index], [a,b]=idsAt();
  $("prev").disabled=!index; $("next").disabled=index+1>=list.length;
  $("empty").hidden=!!r; $("detail").hidden=!r; $("save").disabled=!r;
  $("count").textContent=(r?num(index+1):"0")+" / "+num(list.length);
  if(!r) return;
  $("uid").textContent=r[0]+" · 路线 "+r[1];
  $("route").textContent=sameRoute?"退出同路线":"同一路线";
  $("nav").hidden=standalone || $("panel").value!=="held";
  $("nav").href="navigation.html#view=loss&uid="+encodeURIComponent(r[0]);
  $("clauses").replaceChildren();
  showParts(r,r[3],"参考","FGR2R",null,"");
  showParts(r,chosen(r,a),"A · "+methods[ids[a]],(chosen(r,a).length+1)+" 段",a,"a");
  showParts(r,chosen(r,b),"B · "+methods[ids[b]],(chosen(r,b).length+1)+" 段",b,"b");
  const t=data[$("panel").value].thresholds;
  $("legend").textContent="开发阈值 A "+t[a].toFixed(2)+"，B "+t[b].toFixed(2)+"。段长条件模型与切点配对模型显示边际概率，实际决策按整句联合概率计算。其他模型按间隙阈值和段数上限选点。";
  const probs=decoded(r);
  $("gaps").replaceChildren();
  for(let j=1;j<r[2].length;j++){
    const y=r[3].includes(j), x=chosen(r,a).includes(j), z=chosen(r,b).includes(j);
    if(!$("every").checked && !(x||y||z))continue;
    const tr=node("tr",undefined,(x!==y||z!==y)?"hot":"");
    const word=node("td",j+" · "+r[2][j].trim());
    word.title=r[2][j-1]+"│ "+r[2][j]; word.lang="en";
    tr.append(word,node("td",y?"切开":"保留"));
    for (const [k,yes] of [[a,x],[b,z]]) {
      tr.append(node("td",probs[k][j-1].toFixed(4)),node("td",yes?"切开":"保留",yes!==y?"bad":""));
    }
    $("gaps").append(tr);
  }
  if(!$("gaps").children.length) {
    const tr=node("tr"), td=node("td","没有选中的内部切点");
    td.colSpan=6; tr.append(td); $("gaps").append(tr);
  }
}
function clear() {
  sameRoute=""; $("filter").value="all"; $("scene").value=""; $("find").value=""; $("order").value="error";
}
function ensureDifferent(which) {
  const i=ids.indexOf($(which).value), other=which==="left"?"right":"left";
  if($(which).value===$(other).value) $(other).value=ids[(i+1)%ids.length];
}
$("panel").onchange=()=>{clear();refresh();};
for(const id of ["left","right"]) $(id).onchange=()=>{ensureDifferent(id); clear();refresh();};
$("swap").onclick=()=>{const x=$("left").value;$("left").value=$("right").value;$("right").value=x;clear();refresh();};
for(const id of ["distinct","free"]) $(id).onchange=()=>{clear();refresh();};
$("quick").onclick=e=>{
  if(!e.target.dataset.which)return;
  const next=e.target.dataset.which, toggle=$("filter").value===next;
  clear(); if(!toggle)$("filter").value=next;
  filter(); $("details").scrollIntoView({block:"start"});
};
for(const id of ["filter","scene","order"]) $(id).onchange=()=>{sameRoute="";filter();};
$("find").oninput=()=>{sameRoute="";filter();}; $("every").onchange=draw;
$("clear").onclick=()=>{clear();filter();};
$("next").onclick=()=>{if(index+1<list.length){index++;draw();}};
$("prev").onclick=()=>{if(index>0){index--;draw();}};
$("route").onclick=()=>{
  const r=list[index], exit=!!sameRoute;
  clear(); if(!exit)sameRoute=r[0].split("/")[0]+"/"+r[1];
  filter(r[0]);
};
$("save").onclick=()=>{
  const r=list[index], scores=decoded(r);
  const payload={panel:$("panel").value,uid:r[0],route:r[1],text:r[2].join(""),units:r[2],reference:r[3],
    models:ids.map((key,k)=>({key,threshold:data[$("panel").value].thresholds[k],
      nll:r[4][k][0],gaps:r[2].length-1,bce:mean(r,k),cuts:r[4][k][1],unbounded:r[4][k][2]||r[4][k][1],
      valid:Boolean(r[4][k][3]),marginals_float32:scores[k]}))};
  const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:"application/json"}));
  const link=node("a"); link.href=url;link.download=r[0].replace(/[^A-Za-z0-9_-]/g,"_")+".json";link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1500);
};
ensureDifferent("left");
refresh();
if(query.has("uid")) filter(query.get("uid"));
})();
