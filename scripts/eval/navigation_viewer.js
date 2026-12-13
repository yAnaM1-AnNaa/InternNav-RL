"use strict";
(() => {
const $=id=>document.getElementById(id);
window.addEventListener("error",e=>{$("scriptError").hidden=false;$("scriptError").textContent=e.message;});
const data=JSON.parse($("dataset").textContent);
$("dataset").remove();
const rows=data.rows;
const labels=["基线","覆盖记忆 + 起点"], colors=["#0067a0","#b84a0c"];
const acts=["前进","左转","右转","停车","受阻","预算耗尽","计划无效","重复计划","分段超时"];
const status={done:"停车",blocked:"受阻",timeout:"超时",invalid_plan:"计划无效",repeated_plan:"重复计划",step_limit:"分段超时"};
const pattern={"00":"均失败","01":"仅覆盖成功","10":"仅基线成功","11":"均成功"};
const causes={exact:"切点与实词序列完全匹配",wrong_boundary:"切点偏差",changed_words:"实词序列有变化",invalid_json:"JSON 无法解析",invalid_command:"不能作为执行清单",over_six:"超过六段上限"};
const names={reference:"上轮 N1",seed42_e2:"N1 · 42 / E2",context:"原文 GRU",augment:"增强 GRU"};
const modelName=k=>names[k]||k.replace(/^seed/,"N1 · ").replace(/^gray/,"灰图 · ").replace(/_e/," / E");
const count=v=>v.toLocaleString("en-US");
const pct=v=>(100*v).toFixed(2)+"%";
const pp=v=>(v>0?"+":"")+(v*100).toFixed(2);
const signed=v=>(v>0?"+":"")+v.toFixed(2);
const make=(tag,txt,cls)=>{
  const el=document.createElement(tag);
  if(txt!==undefined)el.textContent=txt;
  if(cls)el.className=cls;
  return el;
};
const append=(parent,...kids)=>{parent.append(...kids);return parent;};
const badge=(str,cls)=>make("span",str,"mark "+(cls||""));
const svg=(parent,kind,props={},label)=>{
  const el=document.createElementNS("http://www.w3.org/2000/svg",kind);
  for(const [k,v] of Object.entries(props))el.setAttribute(k,v);
  if(label!==undefined)el.textContent=label;
  parent.append(el);return el;
};
function line(box,x1,y1,x2,y2,stroke,width=1,dash=""){
  svg(box,"line",{x1,y1,x2,y2,stroke,"stroke-width":width,"stroke-dasharray":dash});
}
function caption(box,x,y,label,anchor="start",fill="#425e65",size=13){
  return svg(box,"text",{x,y,fill,"font-size":size,"text-anchor":anchor},label);
}
function trace(box,coordinates,stroke,width=2,opacity=1,dash=""){
  svg(box,"polyline",{points:coordinates.map(p=>p.join(",")).join(" "),fill:"none",stroke,opacity,
      "stroke-width":width,"stroke-linecap":"round","stroke-linejoin":"round","stroke-dasharray":dash});
}
const currentOrder=["01","10","11","00"].flatMap(k=>data.review[k].examples);
const priority=new Map(currentOrder.map((k,i)=>[k,i]));
const rank=x=>priority.get(x.uid)??100;
let selected=[], index=0, routeOnly=null, tab="motion", method=1, frame=0, last=0, timer=null;
const size=32, row=()=>selected[index];
const searchText=r=>[r.uid,r.scene,r.route,r.text].join(" ").toLowerCase();
function stopPlay(){clearInterval(timer);timer=null;$("play").textContent="播放";}
function top(){
  const total=rows.length;
  $("population").textContent=data.scenes+" 个场景  ·  "+data.routes+" 条路线  ·  "+count(total)+" 条指令";
  for(const [j,name] of labels.entries()){
    const n=rows.filter(x=>x.pair[j].ok).length;
    const card=make("div",undefined,"stat");
    $("stats").append(append(card,make("span",name,j?"b":"a"),make("b",pct(n/total),j?"b":"a"),
                            make("small",count(n)+" / "+count(total)+" 个回合成功")));
  }
  const a=make("div",undefined,"stat"), b=make("div",undefined,"stat");
  $("stats").append(append(a,make("span","场景等权 SR 差"),make("b",pp(data.delta)+" pp"),
                 make("small","95% 区间 ["+data.ci.map(pp).join(", ")+"]")),
    append(b,make("span","N1 第 2 轮整句匹配率"),make("b",pct(rows.filter(r=>r.outputs[1].ok).length/total)),
           make("small","计算损失 · "+count(rows.filter(r=>!r.reason).length)+" 条原文")));
  for(const scene of [...new Set(rows.map(r=>r.scene))].sort())$("scene").add(new Option(scene,scene));
  for(let n=1;n<=data.through;n++)$("phrasing").add(new Option("第 "+n+" 种说法",String(n)));
  $("related").hidden=data.through===1;
  $("filter").options[0].textContent="含截图的 "+currentOrder.length+" 例";
  for(const [i,k] of data.tags.entries()){
    const b=make("button",modelName(k));b.onclick=()=>{method=i;drawText();};$("sourceTabs").append(b);
  }
}
const stopFilters=["active","rescued","harmed","extraFalse"];
const marker=m=>$("stopPolicy").value==="joint"?m.joint:m;
const reason={neither:"未触发",history_gain:"历史预测",spin:"连续转向",both:"同时触发"};
if(!data.joint)$("stopPolicy").hidden=true;
function matches(r,f){
  const [old,fresh]=r.outputs;
  if(f==="all")return true;
  if(f==="photos")return r.photo;
  if(f==="missed")return r.pair.some(m=>m.first!==null&&!m.ok);
  if(f==="active")return r.pair.some(m=>m.ok!==marker(m).gated);
  if(f==="rescued")return r.pair.some(m=>!m.ok&&marker(m).gated);
  if(f==="harmed")return r.pair.some(m=>m.ok&&!marker(m).gated);
  if(f==="extraFalse")return r.pair.some(m=>marker(m).falseStop&&(m.ok||m.status!=="done"));
  if(f==="won")return !old.ok&&fresh.ok;
  if(f==="lost")return old.ok&&!fresh.ok;
  if(f==="diverge")return old.ok&&!fresh.ok&&fresh.ce<old.ce;
  if(f==="invalid")return !fresh.valid;
  if(f==="excluded")return !!r.reason;
  return f===r.category;
}
function filter(target){
  stopPlay();
  const text=$("find").value.toLowerCase().trim(), area=$("scene").value, part=$("phrasing").value;
  const f=$("filter").value, sort=$("sort").value;
  const exactId=text.includes("/")&&rows.some(r=>r.uid.toLowerCase()===text);
  selected=rows.filter(r=>(!exactId||r.uid.toLowerCase()===text)&&(!routeOnly||(r.route===routeOnly.route&&r.scene===routeOnly.scene))&&
    (!text||searchText(r).includes(text))&&(!area||r.scene===area)&&(!part||r.part===+part)&&matches(r,f));
  const value=r=>sort==="loss"?(r.outputs[1].ce??-1):sort==="gain"?r.pair[0].ne-r.pair[1].ne:
    sort==="long"?r.pair[0].path[0][3]:-rank(r);
  selected.sort((a,b)=>value(b)-value(a)||a.uid.localeCompare(b.uid));
  index=Math.max(0,selected.findIndex(t=>t.uid===target));
  $("matches").textContent=count(selected.length)+" / "+count(rows.length)+" 条";
  const empty=!selected.length;
  $("empty").hidden=!empty;$("sheet").hidden=empty;$("download").disabled=empty;$("related").disabled=empty;
  $("related").textContent=routeOnly?"返回全部路线":"只看同路线";
  if(["won","lost","diverge","invalid","excluded"].includes(f)||sort==="loss"){tab="text";method=1;}
  if(stopFilters.includes(f)){ $("gate").checked=true;tab="motion"; }
  renderRow(false);
}
function refreshList(scrollTo){
  const start=Math.floor(index/size)*size, n=selected.length;
  const list=$("list");list.replaceChildren();
  $("prevPage").disabled=start===0;$("nextPage").disabled=start+size>=n;
  $("page").textContent=n?(start+1)+"–"+Math.min(start+size,n):"0";
  for(let i=start;i<Math.min(n,start+size);i++){
    const r=selected[i],btn=make("button",undefined,"case");
    btn.setAttribute("aria-current",String(i===index));
    const line=make("span",undefined,"bar");
    line.append(make("code",r.uid),badge(pattern[r.category],r.category==="01"?"good":r.category==="10"?"warn":""));
    const info="路线 "+r.route+" · 说法 "+r.part+(r.photo?" · 含图":"");
    append(btn,line,make("span",r.text,"line"),make("span",info,"muted"));
    btn.onclick=()=>{index=i;renderRow(false);};list.append(btn);
  }
  const focused=list.querySelector('[aria-current="true"]');
  if(focused&&scrollTo){
    if(list.scrollWidth>list.clientWidth+1)list.scrollLeft=focused.offsetLeft-list.offsetLeft;
    else list.scrollTop=Math.max(0,focused.offsetTop-list.offsetTop-(list.clientHeight-focused.offsetHeight)/2);
  }
}
function setTab(name){
  tab=name;stopPlay();
  $("motion").hidden=tab!=="motion";$("text").hidden=tab!=="text";
  $("tabMotion").setAttribute("aria-pressed",String(tab==="motion"));
  $("tabText").setAttribute("aria-pressed",String(tab==="text"));
  if(row()){if(tab==="motion")drawFrame();else drawText();}
}
function renderRow(scrollTo){
  stopPlay();refreshList(scrollTo);const r=row();if(!r)return;
  $("prev").disabled=!index;$("next").disabled=index===selected.length-1;
  $("uid").textContent=r.uid+"　/　"+(index+1)+" · "+selected.length;
  $("instruction").textContent=r.text;
  const meta=$("metadata");meta.replaceChildren();
  ["路线 "+r.route,"说法 "+r.part,"起点距离 "+r.pair[0].path[0][3].toFixed(2)+" m",r.unshared?"起点画面未重用":"与旧对照共享起点画面"].forEach(t=>meta.append(make("span",t)));
  last=Math.max(...r.pair.map(v=>v.path.length-1));
  frame=last;$("time").max=last;$("cards").replaceChildren();
  for(const [j,v] of r.pair.entries()){
    const name=make("h3",undefined,j?"b":"a");
    append(name,make("i",undefined,"dot"),make("span",labels[j]),
      badge(v.ok?"成功":(v.status==="done"?"误停":status[v.status]),v.ok?"good":"warn"));
    const metrics=make("div",undefined,"details");
    for(const [key,value] of [["终点",v.ne.toFixed(2)+" m"],["SPL",pct(v.s)],["nDTW",pct(v.n)],["S2",Object.keys(v.q).length]])
      metrics.append(append(make("span",key+" "),make("b",value)));
    const when=v.first===null?"从未进入目标范围":"首次进入 "+v.first+" 步 · 范围内首次请求 "+(v.opportunity===null?"无":v.opportunity+" 步");
    const card=make("section",undefined,"tile");
    $("cards").append(append(card,name,metrics,make("small",when,"tip")));
  }
  $("diff").disabled=r.first.action===null;
  $("diff").textContent=r.first.action===null?"动作相同":"分歧步 "+r.first.action;
  $("entered").disabled=r.pair.every(m=>m.first===null);
  $("height").textContent="单位为米。目标与起点高差 "+signed(r.goal[2])+" m。图中不含墙体和楼层。";
  const when=x=>x===null?"无差异":x+" 步";
  $("explain").textContent="首次差异　历史图 "+when(r.first.frames)+"　回复 "+when(r.first.text)+"　动作 "+when(r.first.action)+
    "。步号从 0 起，标记动作前的观测。图像每 12 步及部分终止步留存。两组回合按步号对齐，不代表同时到达相同位置。";
  $("signals").replaceChildren();
  for(const [j,v] of r.pair.entries()){
    const el=make("figure",undefined,"photo"),note=make("figcaption");
    if(r.photo){
      const img=make("img");img.alt=labels[j]+"的相机画面";el.append(img);
    }
    const box=make("div",undefined,"feedback "+(j?"b":"a"));
    el.append(note,box);$("signals").append(el);
  }
  setTab(tab);
}
function plotMap(r){
  const box=$("track");box.replaceChildren();
  const all=r.pair.flatMap(m=>m.path).concat([r.goal]);
  const x=all.map(a=>a[0]),y=all.map(a=>a[1]);
  const mid=a=>(Math.min(...a)+Math.max(...a))/2;
  const x0=mid(x),y0=mid(y),factor=Math.min(339/Math.max(4,Math.max(...x)-Math.min(...x)),
    184/Math.max(4,Math.max(...y)-Math.min(...y)));
  const X=t=>210+(t-x0)*factor,Y=t=>125-(t-y0)*factor;
  const unit=[.5,1,2,5,10,20].find(n=>factor*n>=35)||25;
  for(let x=Math.ceil((x0-210/factor)/unit)*unit;X(x)<420;x+=unit)line(box,X(x),0,X(x),260,"#e4ebe7");
  for(let y=Math.ceil((y0-135/factor)/unit)*unit;Y(y)>0;y+=unit)line(box,0,Y(y),420,Y(y),"#e4ebe7");
  const goal=[X(r.goal[0]),Y(r.goal[1])];
  svg(box,"circle",{cx:goal[0],cy:goal[1],r:9,fill:"#d3e6dc",stroke:"#006952","stroke-width":1.8});
  svg(box,"circle",{cx:goal[0],cy:goal[1],r:3.5,fill:"#006952"});
  const side=goal[0]>348?-1:1;
  caption(box,goal[0]+side*13,goal[1]+4,"目标",side===1?"start":"end","#006952");
  for(const [j,m] of r.pair.entries()){
    const points=m.path.map(p=>[X(p[0]),Y(p[1])]);
    trace(box,points,colors[j],2,.23,j?"5 4":"");
    trace(box,points.slice(0,frame+1),colors[j],j?2.7:3,1,j?"6 4":"");
  }
  svg(box,"circle",{cx:X(0),cy:Y(0),r:4,fill:"#243942",stroke:"white"});
  caption(box,X(0),Y(0)+18,"起点","middle","#243942");
  line(box,14,241,14+unit*factor,241,"#425e65",2);
  caption(box,14+unit*factor+6,245,unit+" m");
  for(const [j,m] of r.pair.entries()){
    const idx=Math.min(frame,m.path.length-1), p=m.path[idx];
    if($("gate").checked && marker(m).cut!==null){
      const g=m.path[marker(m).cut];svg(box,"circle",{cx:X(g[0]),cy:Y(g[1]),r:11,
        stroke:colors[j],"stroke-width":2.1,"stroke-dasharray":"3 2",fill:"none"});
    }
    const rot=p[4]??m.path[idx-1]?.[4]??0;
    const t="translate("+X(p[0])+" "+Y(p[1])+") rotate("+(-rot)+")";
    svg(box,"path",{d:"M0 -10 L7 7 L0 4 L-7 7Z",transform:t+(j?" scale(.82)":" scale(1.25)"),
      fill:colors[j],stroke:"#fff","stroke-width":1.25});
  }
}
function plotDistance(r){
  const box=$("distance");box.replaceChildren();
  const bound=Math.max(4,...r.pair.flatMap(v=>v.path.map(p=>p[3])));
  const step=[1,2,3,4,5,10,20,25].find(t=>bound/t<=5)||Math.ceil(bound/5);
  const end=step*Math.ceil(bound/step),X=i=>33+365*i/Math.max(last,1),Y=v=>224-203*v/end;
  svg(box,"rect",{x:33,y:Y(3),width:365,height:224-Y(3),fill:"#d9ebdf"});
  for(let k=0;k<=end;k+=step){
    line(box,33,Y(k),398,Y(k),"#d9e3dd");caption(box,24,Y(k)+5,k,"end");
  }
  line(box,33,Y(3),398,Y(3),"#308966",1.5,"4 2");
  const hop=Math.max(1,Math.ceil(last/5));
  for(let k=0;k<last-hop/2;k+=hop)caption(box,X(k),246,k,"middle");
  caption(box,X(last),246,last,"middle");
  line(box,X(frame),20,X(frame),224,"#264751",1.5,"3 3");
  for(const [j,m] of r.pair.entries()){
    const pts=m.path.map((p,i)=>[X(i),Y(p[3])]);
    trace(box,pts,colors[j],2.4,1,j?"6 4":"");
    const point=pts[Math.min(frame,pts.length-1)];
    svg(box,"circle",{cx:point[0],cy:point[1],r:j?4:6,fill:colors[j],stroke:"white","stroke-width":1});
    if($("gate").checked&&marker(m).cut!==null){
      const [x,y]=pts[marker(m).cut];svg(box,"rect",{x:x-5,y:y-5,width:10,height:10,fill:colors[j],stroke:"white"});
    }
  }
}
function drawFrame(){
  const r=row(); if(!r)return;
  $("time").value=frame;$("cursor").textContent=frame+" / "+last;
  $("back").disabled=frame===0;$("ahead").disabled=frame===last;
  plotMap(r);plotDistance(r);
  for(const [j,v] of r.pair.entries()){
    const step=Math.min(frame,v.path.length-1), point=v.path[step],figure=$("signals").children[j];
    const img=figure.querySelector("img"), label=figure.querySelector("figcaption"),box=figure.querySelector(".feedback");
    const keys=Object.keys(v.photos).map(Number).filter(t=>t<=step);
    if(img&&keys.length){
      const id=Math.max(...keys);
      if(img.dataset.step!==String(id)){img.src="data:image/jpeg;base64,"+v.photos[id];img.dataset.step=id;}
      label.textContent=labels[j]+" · 第 "+id+" 步截图"+(step===id?"":"（上次留存）");
    } else label.textContent=labels[j]+" · 本例仅记录轨迹";
    const action=acts[point[5]]+(point[6]?" · 碰撞":"");
    box.replaceChildren(make("strong",step+" 步　"+action+"　"+point[3].toFixed(2)+" m"));
    const history=Object.keys(v.q).map(Number).filter(n=>n<=step);
    const idx=Math.max(...history);
    if(idx>=0){
      const [ids,replies]=v.q[idx];
      box.append(make("div",(idx===step?"S2":"上次 S2 · "+idx+" 步")+"　"+replies.join(" → ")),
                 make("div","图像编号　"+ids.join(" / ")));
    } else box.append(make("div","未调用 S2"));
    if(step<frame)box.append(make("div","该回合已结束"));
  }
  $("recovery").hidden=!$("gate").checked;
  $("trigger").disabled=r.pair.every(m=>marker(m).cut===null);
  const gating=r.pair.map((m,i)=>{
    const t=marker(m);
    return labels[i]+(t.cut===null?"未触发":"第 "+t.cut+" 步因"+reason[t.stopReason]+"停车，"+(t.gated?"成功":"误停"));
  });
  const note=$("stopPolicy").value==="joint"?"组合规则在前两种说法上提出，第三种说法用于检验。":"门槛来自旧路线。";
  $("recovery").textContent="虚线圈和方块标记提前停车。"+gating.join("。")+"。"+note+"主轨迹保持原样，停车验证只重放触发前的动作。";
}
function goto(t){
  frame=Math.max(0,Math.min(last,Math.round(t)));drawFrame();
}
function seek(t){stopPlay();goto(t);}
function modelDetails(x){
  if(x.spans)return x.spans;
  try{
    const parts=JSON.parse(x.text);
    if(Array.isArray(parts)&&parts.length&&parts.every(p=>typeof p==="string"))return parts;
  }catch(err){}
  return [x.text];
}
function unchanged(x,y){
  const scores=Array.from({length:x.length+1},()=>Array(y.length+1).fill(0));
  const a=x.map(s=>s.trim()), b=y.map(s=>s.trim());
  for(let i=a.length-1;i>=0;i--)for(let j=b.length-1;j>=0;j--){
    scores[i][j]=a[i]===b[j]?1+scores[i+1][j+1]:Math.max(scores[i+1][j],scores[i][j+1]);
  }
  let i=0,j=0;const left=new Set(),right=new Set();
  while(i<a.length&&j<b.length){
    if(a[i]===b[j]){left.add(i++);right.add(j++);}
    else if(scores[i+1][j]>=scores[i][j+1])i++;else j++;
  }
  return [left,right];
}
function block(title,fragments,same){
  const list=make("ol");
  for(let i=0;i<fragments.length;i++){
    const s=fragments[i].trim();
    list.append(make("li",s,same.has(i)?"":"diff"));
  }
  list.lang="en";
  return append(make("section"),make("h3",title),list);
}
function drawText(){
  const r=row(), x=r.outputs[method];
  for(const [i,el] of [...$("sourceTabs").children].entries())el.setAttribute("aria-pressed",String(i===method));
  const parts=modelDetails(x), label=modelName(data.tags[method]);
  const cause=causes[x.category]||(!x.valid?"无法执行":x.ok?"切分匹配":"切点偏差");
  const statusElement=$("splitStatus");
  statusElement.replaceChildren(badge(x.ok?"全对":"未全对",x.ok?"good":"warn"),
    make("span","　"+cause+"。橙色标出按顺序无法逐段匹配的文字。","small"));
  const a=$("lossSummary");a.replaceChildren();
  const metric=(key,value)=>a.append(append(make("div"),make("small",key),make("b",value)));
  if(x.ce!==undefined){
    metric(x.spans?"实词间隙 BCE":"答案 token CE",x.ce.toFixed(5));
    metric(x.spans?"实词间隙数":"监督 token 数",x.gaps??x.tokens);
    if(!x.spans){
      metric("分隔符 CE",x.separators?x.sep.toFixed(4):"—");
      metric("相较上轮 N1",method===0?"基线":(x.ce>r.outputs[0].ce?"+":"")+(x.ce-r.outputs[0].ce).toFixed(5));
    }
  }else{
    a.append(make("small",r.reason==="over_six"?"参考超过六段。未计入损失，保留在生成评分中。":"参考清单未通过协议。未计入损失，保留在生成评分中。"));
  }
  const [sameA,sameB]=unchanged(r.gold,parts);
  $("blocks").replaceChildren(block("算法参考 · 原文还原",r.gold,sameA),block(label+(x.spans?" · 原文切分":" · 生成文本"),parts,sameB));
  const table=$("table");table.replaceChildren();
  r.outputs.forEach((q,i)=>{
    const tr=make("tr",undefined,method===i?"current":"");
    const key=make("button",modelName(data.tags[i]),"link");
    key.onclick=()=>{method=i;drawText();};
    tr.append(append(make("td"),key),make("td",q.ok?"是":"否"),make("td",q.valid?"合规":"拒绝"),
      make("td",q.ce===undefined?"—":q.ce.toFixed(5)),make("td",q.spans?q.gaps+" 间隙":(q.tokens?q.tokens+" token":"—")));
    table.append(tr);
  });
}
function reset(target){
  $("scene").value="";$("find").value="";$("phrasing").value="";
  $("filter").value="all";$("sort").value="uid";routeOnly=null;filter(target);
}
for(const id of ["find","scene","phrasing","filter","sort"]){
  $(id).addEventListener(id==="find"?"input":"change",()=>{
    routeOnly=null;
    if(id!=="filter"&&$("filter").value==="photos")$("filter").value="all";
    filter();
  });
}
$("reset").onclick=()=>{tab="motion";method=1;$("gate").checked=false;$("stopPolicy").value="history";reset();};
$("related").onclick=()=>{
  const current=row();
  if(routeOnly){reset(current.uid);return;}
  reset(current.uid);routeOnly=current;filter(current.uid);
};
$("prev").onclick=()=>{if(index>0){index--;renderRow(true);}};
$("next").onclick=()=>{if(index+1<selected.length){index++;renderRow(true);}};
$("prevPage").onclick=()=>{index=Math.max(0,(Math.floor(index/size)-1)*size);renderRow(true);};
$("nextPage").onclick=()=>{index=Math.min((Math.floor(index/size)+1)*size,selected.length-1);renderRow(true);};
$("tabMotion").onclick=()=>setTab("motion");$("tabText").onclick=()=>setTab("text");
$("time").oninput=e=>seek(+e.target.value);
$("finish").onclick=()=>seek(last);$("diff").onclick=()=>seek(row().first.action);
$("back").onclick=()=>seek(frame-1);$("ahead").onclick=()=>seek(frame+1);
$("entered").onclick=()=>seek(Math.min(...row().pair.filter(m=>m.first!==null).map(m=>m.first)));
$("gate").onchange=drawFrame;
$("stopPolicy").onchange=()=>{
  $("gate").checked=true;
  if(stopFilters.includes($("filter").value))filter(row()?.uid);
  else drawFrame();
};
$("trigger").onclick=()=>{
  $("gate").checked=true;
  seek(Math.min(...row().pair.map(m=>marker(m).cut).filter(c=>c!==null)));
};
$("play").onclick=()=>{
  if(timer){stopPlay();return;}
  if(frame>=last)goto(0);$("play").textContent="暂停";
  timer=setInterval(()=>{goto(frame+1);if(frame>=last)stopPlay();},230);
};
document.addEventListener("visibilitychange",()=>{if(document.hidden)stopPlay();});
$("distance").onclick=e=>{
  const box=$("distance").getBoundingClientRect();
  seek(((e.clientX-box.left)*420/box.width-33)*last/365);
};
$("download").onclick=()=>{
  const r=row();
  const exportRow={...r,models:data.tags,actions:acts,columns:["right_m","forward_m","height_m","geodesic_m","left_deg","action","collision","inside"],modes:["bounded","coverage_start"],panel:data.checksums};
  const blob=new Blob([JSON.stringify(exportRow,null,2)],{type:"application/json"});
  const link=make("a");link.href=URL.createObjectURL(blob);
  link.download="vln-"+r.uid.replace("/","-")+".json";
  document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(link.href),1200);
};
top();
const query=new URLSearchParams(location.hash.slice(1));
if(query.get("view")==="loss"){tab="text";$("filter").value="all";$("sort").value="loss";}
if(query.has("uid"))$("filter").value="all";
filter(query.get("uid"));
})();
