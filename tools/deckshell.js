/* GL-LLMOps deck shell: this course's own line sigils (parts wake on hover, via living-ui motion classes) + navigation. */
(function(){
  const NS="http://www.w3.org/2000/svg";
  const el=(t,a,p)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e;};
  const L="lu-line";
  const S={
    graph(g){el("path",{d:"M12 34L24 14L36 34Z",class:L+" lu-soft"},g);el("path",{d:"M12 34L24 14",class:L+" lu-tail"},g);
      [[12,34],[24,14],[36,34]].forEach(([x,y],i)=>el("circle",{cx:x,cy:y,r:4.2,class:i===1?"lu-core":L+" lu-fill"},g));},
    gate(g){el("path",{d:"M24 6L37 19L24 32L11 19Z",class:L+" lu-fill"},g);el("path",{d:"M24 32V38M24 38H9M24 38H39",class:L+" lu-draw"},g);el("circle",{cx:24,cy:19,r:2.6,class:"lu-core"},g);},
    docs(g){el("rect",{x:8,y:11,width:20,height:25,rx:3,class:L+" lu-soft"},g);el("rect",{x:13,y:7,width:20,height:25,rx:3,class:L+" lu-fill"},g);
      el("path",{d:"M17 14H29M17 19H29M17 24H25",class:L+" lu-draw"},g);[0,1].forEach(i=>el("circle",{cx:34,cy:35,r:5+i*3,class:L+" lu-ripple",style:`--k:${i}`},g));},
    grade(g){el("circle",{cx:24,cy:24,r:16,class:L},g);el("path",{d:"M16 24L22 30L33 17",class:L+" lu-key lu-draw"},g);[0,1].forEach(i=>el("circle",{cx:24,cy:24,r:18+i*3,class:L+" lu-ripple lu-soft",style:`--k:${i}`},g));},
    globe(g){el("circle",{cx:24,cy:24,r:17,class:L},g);el("path",{d:"M7 24H41",class:L+" lu-soft"},g);
      const s=el("g",{class:"lu-spin"},g);el("ellipse",{cx:24,cy:24,rx:8,ry:17,class:L},s);el("circle",{cx:24,cy:7,r:2.4,class:"lu-core"},s);},
    report(g){el("path",{d:"M12 7H30L37 14V41H12Z",class:L+" lu-fill"},g);el("path",{d:"M30 7V14H37",class:L},g);el("path",{d:"M17 21H32M17 27H32M17 33H27",class:L+" lu-draw"},g);},
    state(g){el("path",{d:"M17 9C11 9 13 20 8 24C13 28 11 39 17 39M31 9C37 9 35 20 40 24C35 28 37 39 31 39",class:L},g);
      [16,24,32].forEach((y,i)=>el("circle",{cx:24,cy:y,r:2.4,class:"lu-star",style:`--k:${i}`},g));},
    gateway(g){el("path",{d:"M9 40V20C9 11 15 7 24 7C33 7 39 11 39 20V40",class:L},g);el("path",{d:"M4 30H44",class:L+" lu-tail"},g);el("circle",{cx:24,cy:20,r:3,class:"lu-core"},g);},
    trace(g){el("path",{d:"M8 8V40",class:L+" lu-soft"},g);[[8,12,30],[14,20,22],[14,28,14],[20,36,18]].forEach(([x,y,w])=>el("path",{d:`M${x} ${y}H${x+w}`,class:L+" lu-key lu-draw"},g));},
    registry(g){[0,1,2].forEach(i=>el("path",{d:`M${8+i*3} ${10+i*8}H${28+i*3}L${35+i*3} ${15+i*8}L${28+i*3} ${20+i*8}H${8+i*3}Z`,class:L+(i===2?" lu-fill":" lu-soft")},g));el("circle",{cx:19,cy:31,r:2.2,class:"lu-core"},g);},
    coin(g){el("circle",{cx:24,cy:24,r:15,class:L+" lu-fill"},g);el("path",{d:"M28 18C26 16 20 16 20 20C20 24 28 23 28 28C28 32 21 32 19 30M24 13V35",class:L+" lu-draw"},g);[0,1].forEach(i=>el("circle",{cx:24,cy:24,r:18+i*3,class:L+" lu-ripple lu-soft",style:`--k:${i}`},g));},
    shield(g){el("path",{d:"M24 6L39 12V23C39 32 32 39 24 42C16 39 9 32 9 23V12Z",class:L+" lu-fill"},g);el("path",{d:"M17 24L22 29L31 19",class:L+" lu-key lu-draw"},g);},
    flask(g){el("path",{d:"M19 7H29M20 7V19L10 37C9 40 11 42 14 42H34C37 42 39 40 38 37L28 19V7",class:L},g);el("path",{d:"M14 33H34",class:L+" lu-soft"},g);
      [[20,37],[26,35],[30,38]].forEach(([x,y],i)=>el("circle",{cx:x,cy:y,r:1.8,class:"lu-star",style:`--k:${i}`},g));},
    loop(g){const s=el("g",{class:"lu-spin"},g);el("path",{d:"M38 24A14 14 0 1 1 30 11",class:L+" lu-key"},s);el("path",{d:"M30 5L31 12L24 13",class:L},s);el("circle",{cx:24,cy:24,r:3,class:"lu-core"},g);},
    server(g){[9,20,31].forEach((y,i)=>{el("rect",{x:8,y,width:32,height:8,rx:2,class:L+(i===1?" lu-fill":"")},g);el("circle",{cx:34,cy:y+4,r:1.6,class:"lu-star",style:`--k:${i}`},g);});},
    bridge(g){el("path",{d:"M5 30H43M9 30C13 18 35 18 39 30",class:L},g);el("path",{d:"M14 30V25M24 30V20M34 30V25",class:L+" lu-soft"},g);el("path",{d:"M5 36H43",class:L+" lu-tail"},g);},
    chart(g){[[10,30,8],[19,22,16],[28,14,24],[37,26,12]].forEach(([x,y,h])=>el("rect",{x:x-3,y,width:6,height:h,rx:1.5,class:L+" lu-fill"},g));el("path",{d:"M7 28L16 20L25 12L34 22L41 16",class:L+" lu-draw"},g);},
    key(g){el("circle",{cx:16,cy:24,r:8,class:L+" lu-fill"},g);el("path",{d:"M24 24H42M36 24V30M41 24V28",class:L+" lu-draw"},g);el("circle",{cx:16,cy:24,r:2.4,class:"lu-core"},g);},
    bug(g){el("ellipse",{cx:24,cy:27,rx:9,ry:12,class:L+" lu-fill"},g);el("path",{d:"M24 15V39M15 22L8 18M15 30L7 31M33 22L40 18M33 30L41 31M20 15L17 9M28 15L31 9",class:L+" lu-draw"},g);},
  };
  function draw(root){(root||document).querySelectorAll("svg[data-csig]:not([data-drawn])").forEach(svg=>{
    svg.setAttribute("viewBox","0 0 48 48");svg.setAttribute("aria-hidden","true");svg.classList.add("lu-sigil");svg.dataset.drawn="1";
    const f=S[svg.dataset.csig];if(f)f(el("g",{},svg));if(svg.hasAttribute("data-live"))svg.classList.add("lu-live");});}
  function mark(svg){if(!svg)return;svg.setAttribute("viewBox","0 0 48 48");svg.classList.add("lu-sigil","lu-live");const g=el("g",{class:"lu-spin"},svg);
    el("circle",{cx:24,cy:24,r:17,class:"lu-line lu-dash"},g);[[24,7],[38.7,32.5],[9.3,32.5]].forEach(([x,y],i)=>el("circle",{cx:x,cy:y,r:3.4,class:i?"lu-line lu-fill":"lu-core"},g));
    const r=el("g",{class:"lu-spin-rev"},svg);el("path",{d:"M24 15L32 29H16Z",class:"lu-line lu-fill"},r);el("circle",{cx:24,cy:24,r:2.4,class:"lu-core"},svg);}
  function start(){
    const slides=[...document.querySelectorAll('.slide')],side=document.querySelector('.side');let lastSec=null;
    slides.forEach((s,i)=>{if(s.dataset.section&&s.dataset.section!==lastSec){const d=document.createElement('div');d.className='sec';d.textContent=s.dataset.section;side.appendChild(d);lastSec=s.dataset.section;}
      const b=document.createElement('button');b.innerHTML='<strong>'+String(i+1).padStart(2,'0')+'</strong><span>'+s.dataset.title+'</span>';b.onclick=()=>go(i);side.appendChild(b);});
    const buttons=[...side.querySelectorAll('button')];let active=0;
    function go(i){active=Math.max(0,Math.min(slides.length-1,i));slides.forEach((s,j)=>s.classList.toggle('active',j===active));buttons.forEach((b,j)=>b.classList.toggle('current',j===active));
      document.getElementById('counter').textContent=(active+1)+' / '+slides.length;document.getElementById('bar').style.width=((active+1)/slides.length*100)+'%';
      document.querySelector('.workspace').scrollTop=0;history.replaceState(null,'','#slide-'+(active+1));
      window.dispatchEvent(new Event('resize'));          // canvases on a slide that was hidden measured 0x0: re-seed them
      document.dispatchEvent(new CustomEvent('slidechange',{detail:{index:active,slide:slides[active]}}));
      buttons[active].scrollIntoView({block:'nearest'});}
    window.go=go;window.deckIndex=()=>active;
    window.toggleFull=()=>{if(!document.fullscreenElement)document.documentElement.requestFullscreen?.();else document.exitFullscreen?.()};
    document.addEventListener('keydown',e=>{if(['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;
      if(e.key==='ArrowRight'||e.key==='PageDown'||e.key===' '){e.preventDefault();go(active+1)}if(e.key==='ArrowLeft'||e.key==='PageUp'){e.preventDefault();go(active-1)}
      if(e.key==='Home')go(0);if(e.key==='End')go(slides.length-1);});
    draw(document);mark(document.getElementById('mark'));
    const start=Number(location.hash.replace('#slide-',''))-1;go(Number.isFinite(start)&&start>=0?start:0);}
  window.DeckShell={draw,mark,start};
})();
