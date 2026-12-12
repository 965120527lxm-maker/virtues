const TILE_SIZE = 512;
const STORAGE_KEY = "xenium-paired-landmarks-v1";
const state = { meta: null, pairs: [], active: 0, views: {} };

function newView(name, canvasId, meta) {
  const canvas = document.getElementById(canvasId);
  const view = { name, canvas, ctx: canvas.getContext("2d"), meta, centerX: meta.width/2, centerY: meta.height/2,
    scale: 1, fitScale: 1, tiles: new Map(), pending: new Set(), pointer: null, ready: false };
  state.views[name] = view;
  new ResizeObserver(() => resizeView(view)).observe(canvas.parentElement);
  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const px = event.clientX - rect.left, py = event.clientY - rect.top;
    const beforeX = view.centerX + (px - rect.width/2)/view.scale;
    const beforeY = view.centerY + (py - rect.height/2)/view.scale;
    view.scale = clamp(view.scale * (event.deltaY < 0 ? 1.22 : 1/1.22), view.fitScale*0.65, 8);
    view.centerX = beforeX - (px - rect.width/2)/view.scale;
    view.centerY = beforeY - (py - rect.height/2)/view.scale;
    draw(view);
  }, { passive:false });
  canvas.addEventListener("pointerdown", event => {
    canvas.setPointerCapture(event.pointerId);
    view.pointer = { x:event.clientX, y:event.clientY, startX:event.clientX, startY:event.clientY, moved:false };
  });
  canvas.addEventListener("pointermove", event => {
    if (!view.pointer) return;
    const dx = event.clientX-view.pointer.x, dy = event.clientY-view.pointer.y;
    if (Math.hypot(event.clientX-view.pointer.startX,event.clientY-view.pointer.startY)>4) view.pointer.moved=true;
    if (view.pointer.moved) {
      view.centerX -= dx/view.scale; view.centerY -= dy/view.scale;
      view.pointer.x=event.clientX; view.pointer.y=event.clientY;
      draw(view);
    }
  });
  canvas.addEventListener("pointerup", event => {
    if (!view.pointer) return;
    const moved=view.pointer.moved; view.pointer=null;
    if (!moved) placePoint(view,event);
  });
  return view;
}

function clamp(x, lo, hi) { return Math.max(lo,Math.min(hi,x)); }
function escapeHtml(s) { return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }

function fitView(view) {
  const w=view.canvas.clientWidth,h=view.canvas.clientHeight;
  if (!w||!h) return;
  view.fitScale=Math.min(w/view.meta.width,h/view.meta.height)*0.94;
  view.scale=view.fitScale; view.centerX=view.meta.width/2; view.centerY=view.meta.height/2;
  draw(view);
}

function resizeView(view) {
  const rect=view.canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
  if (!rect.width||!rect.height) return;
  if(view.canvas.width!==Math.round(rect.width*dpr)||view.canvas.height!==Math.round(rect.height*dpr)){
    view.canvas.width=Math.round(rect.width*dpr);view.canvas.height=Math.round(rect.height*dpr);
  }
  if (!view.ready) { view.ready=true; fitView(view); } else draw(view);
}

function selectedLevel(view) {
  let best=0,bestScore=Infinity;
  for(let i=0;i<view.meta.levels.length;i++){
    const level=view.meta.levels[i];
    const pxPerLevelPixel=view.scale*(view.meta.width/level.width);
    const score=Math.abs(Math.log(Math.max(pxPerLevelPixel,1e-8)/0.9));
    if(score<bestScore){best=i;bestScore=score;}
  }
  return best;
}

function getTile(view, levelIndex, tx, ty) {
  const key=`${levelIndex}/${tx}/${ty}`;
  if(view.tiles.has(key)) return view.tiles.get(key);
  if(view.pending.has(key)) return null;
  view.pending.add(key);
  const img=new Image();
  img.onload=()=>{view.pending.delete(key);view.tiles.set(key,img);draw(view);};
  img.onerror=()=>{view.pending.delete(key);document.getElementById("status").textContent=`Could not load ${view.name} image tile.`;};
  img.src=`/api/tile?layer=${view.name}&level=${levelIndex}&x=${tx}&y=${ty}`;
  return null;
}

function draw(view) {
  if(!view.ready) return;
  const canvas=view.canvas,ctx=view.ctx,dpr=window.devicePixelRatio||1;
  const w=canvas.clientWidth,h=canvas.clientHeight;
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle="#101010";ctx.fillRect(0,0,w,h);
  const levelIndex=selectedLevel(view),level=view.meta.levels[levelIndex];
  const fx=view.meta.width/level.width,fy=view.meta.height/level.height;
  const left=view.centerX-w/(2*view.scale),top=view.centerY-h/(2*view.scale);
  const right=view.centerX+w/(2*view.scale),bottom=view.centerY+h/(2*view.scale);
  const sx0=Math.max(0,Math.floor(left/fx/TILE_SIZE)),sy0=Math.max(0,Math.floor(top/fy/TILE_SIZE));
  const sx1=Math.min(Math.ceil(level.width/TILE_SIZE)-1,Math.floor(right/fx/TILE_SIZE));
  const sy1=Math.min(Math.ceil(level.height/TILE_SIZE)-1,Math.floor(bottom/fy/TILE_SIZE));
  for(let ty=sy0;ty<=sy1;ty++) for(let tx=sx0;tx<=sx1;tx++){
    const img=getTile(view,levelIndex,tx,ty);if(!img)continue;
    const x0=tx*TILE_SIZE*fx,y0=ty*TILE_SIZE*fy;
    const px=w/2+(x0-view.centerX)*view.scale,py=h/2+(y0-view.centerY)*view.scale;
    ctx.drawImage(img,px,py,img.naturalWidth*fx*view.scale,img.naturalHeight*fy*view.scale);
  }
  drawLandmarks(view);
}

function drawLandmarks(view) {
  const ctx=view.ctx,w=view.canvas.clientWidth,h=view.canvas.clientHeight;
  const isHe=view.name==="he",color=isHe?"#ff4c66":"#66dcff";
  ctx.font="bold 13px system-ui,sans-serif";ctx.textAlign="left";ctx.textBaseline="middle";
  for(const p of state.pairs){
    const point=isHe?p.he:p.dapi;if(!point)continue;
    const x=w/2+(point.x-view.centerX)*view.scale,y=h/2+(point.y-view.centerY)*view.scale;
    if(x < -15||y < -15||x>w+15||y>h+15)continue;
    ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
    ctx.lineWidth=1.5;ctx.strokeStyle="#000";ctx.stroke();
    ctx.fillStyle="#fff";ctx.strokeStyle="#000";ctx.lineWidth=3;ctx.strokeText(p.id,x+9,y-8);ctx.fillText(p.id,x+9,y-8);
  }
}

function placePoint(view,event) {
  if(state.active<0||!state.pairs[state.active]){
    document.getElementById("status").textContent="Select or create a pair first.";return;
  }
  const rect=view.canvas.getBoundingClientRect();
  const x=view.centerX+(event.clientX-rect.left-rect.width/2)/view.scale;
  const y=view.centerY+(event.clientY-rect.top-rect.height/2)/view.scale;
  if(x<0||y<0||x>=view.meta.width||y>=view.meta.height)return;
  const pair=state.pairs[state.active];
  pair[view.name]={x:Number(x.toFixed(2)),y:Number(y.toFixed(2))};
  saveState();renderPairs();Object.values(state.views).forEach(draw);
  document.getElementById("status").textContent=`Saved ${pair.id} ${view.name.toUpperCase()} point: (${x.toFixed(1)}, ${y.toFixed(1)}) px`;
}

function saveState(){localStorage.setItem(STORAGE_KEY,JSON.stringify({pairs:state.pairs,active:state.active}));}
function loadState(){
  try{const saved=JSON.parse(localStorage.getItem(STORAGE_KEY)||"{}");if(Array.isArray(saved.pairs))state.pairs=saved.pairs;state.active=Number.isInteger(saved.active)?saved.active:0;}catch{}
  if(!state.pairs.length)state.pairs=[{id:"P01",role:"fit",he:null,dapi:null}];
  state.active=clamp(state.active,0,state.pairs.length-1);
}

function renderPairs(){
  const body=document.getElementById("pairs");body.innerHTML="";
  state.pairs.forEach((p,i)=>{
    const tr=document.createElement("tr");if(i===state.active)tr.className="active";
    const he=p.he?`${p.he.x.toFixed(0)},${p.he.y.toFixed(0)}`:"—";
    const dapi=p.dapi?`${p.dapi.x.toFixed(0)},${p.dapi.y.toFixed(0)}`:"—";
    tr.innerHTML=`<td class="pair-select" data-select="${i}">${escapeHtml(p.id)}</td><td><select data-role="${i}"><option value="fit" ${p.role!=="holdout"?"selected":""}>Fit</option><option value="holdout" ${p.role==="holdout"?"selected":""}>Holdout</option></select></td><td>${he}</td><td>${dapi}</td><td><button class="delete" title="Delete pair" data-delete="${i}">×</button></td>`;
    body.appendChild(tr);
  });
  body.querySelectorAll("[data-select]").forEach(el=>el.addEventListener("click",()=>{state.active=Number(el.dataset.select);saveState();renderPairs();document.getElementById("status").textContent=`Active pair: ${state.pairs[state.active].id}. Click one point in each image.`;}));
  body.querySelectorAll("[data-role]").forEach(el=>el.addEventListener("change",()=>{state.pairs[Number(el.dataset.role)].role=el.value;saveState();}));
  body.querySelectorAll("[data-delete]").forEach(el=>el.addEventListener("click",()=>{const index=Number(el.dataset.delete);state.pairs.splice(index,1);if(!state.pairs.length)state.pairs.push({id:"P01",role:"fit",he:null,dapi:null});state.active=clamp(state.active,0,state.pairs.length-1);saveState();renderPairs();Object.values(state.views).forEach(draw);}));
  Object.values(state.views).forEach(draw);
}

function addPair(){
  const used=new Set(state.pairs.map(p=>p.id));let n=1,id;
  do{id=`P${String(state.pairs.length+n).padStart(2,"0")}`;n++;}while(used.has(id));
  state.pairs.push({id,role:"fit",he:null,dapi:null});state.active=state.pairs.length-1;saveState();renderPairs();
  document.getElementById("status").textContent=`Active pair: ${id}. Click one point in each image.`;
}

function csvCell(value){const s=value==null?"":String(value);return `"${s.replaceAll('"','""')}"`;}
function exportCsv(){
  const lines=[["id","role","he_x","he_y","dapi_x","dapi_y"].map(csvCell).join(",")];
  for(const p of state.pairs){lines.push([p.id,p.role,p.he?.x,p.he?.y,p.dapi?.x,p.dapi?.y].map(csvCell).join(","));}
  const blob=new Blob(["\ufeff"+lines.join("\r\n")],{type:"text/csv;charset=utf-8"});
  const url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download="paired_points.csv";a.click();URL.revokeObjectURL(url);
  document.getElementById("status").textContent=`Downloaded ${state.pairs.length} point pair rows as paired_points.csv.`;
}

async function init(){
  try{
    const response=await fetch("/api/meta");if(!response.ok)throw new Error(`HTTP ${response.status}`);
    state.meta=await response.json();
    const he=newView("he","heCanvas",state.meta.he),dapi=newView("dapi","dapiCanvas",state.meta.dapi);
    document.getElementById("heMeta").textContent=`${he.meta.width.toLocaleString()} × ${he.meta.height.toLocaleString()} full-resolution pixels`;
    document.getElementById("dapiMeta").textContent=`Channel ${dapi.meta.channel} · ${dapi.meta.width.toLocaleString()} × ${dapi.meta.height.toLocaleString()} full-resolution pixels`;
    document.getElementById("coordsMeta").textContent=`Coordinates are full-resolution TIFF pixels; origin is top-left, x increases right, y increases down. H&E clicks are H&E pixels. DAPI clicks are Xenium image pixels. Views are intentionally independent. DAPI display contrast is ${dapi.meta.contrast.map(x=>Number(x).toFixed(0)).join("–")}.`;
    loadState();renderPairs();
    document.getElementById("status").textContent="Ready. Select a pair, then click the corresponding landmark in both panels.";
  }catch(error){document.getElementById("status").textContent=`Could not open image data: ${error.message}`;}
}

document.getElementById("addPair").addEventListener("click",addPair);
document.getElementById("exportCsv").addEventListener("click",exportCsv);
document.getElementById("clearPoints").addEventListener("click",()=>{if(!confirm("Delete all saved point pairs from this browser?"))return;state.pairs=[{id:"P01",role:"fit",he:null,dapi:null}];state.active=0;saveState();renderPairs();document.getElementById("status").textContent="All point pairs cleared.";});
document.querySelectorAll("[data-action]").forEach(button=>button.addEventListener("click",()=>{const view=state.views[button.dataset.view];if(button.dataset.action==="fit")fitView(view);else{const w=view.canvas.clientWidth,h=view.canvas.clientHeight;const factor=button.dataset.action==="in"?1.4:1/1.4;const x=view.centerX,y=view.centerY;view.scale=clamp(view.scale*factor,view.fitScale*0.65,8);view.centerX=x;view.centerY=y;draw(view);}}));
window.addEventListener("resize",()=>Object.values(state.views).forEach(resizeView));
init();
