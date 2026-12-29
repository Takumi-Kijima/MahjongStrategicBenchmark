const fs = require('fs');
const assert = require('assert');
const path = require('path');
const html = fs.readFileSync(path.join(__dirname,'viewer.html'),'utf8');
const script = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m=>m[1]).find(s=>s.includes('const PACKED_DATA='));
const nodes={};
function fake(id){return {id,value:'',disabled:false,_html:'',set innerHTML(v){this._html=v;this.options=[...v.matchAll(/<option value="([^"]*)">/g)].map(m=>({value:m[1]}));},get innerHTML(){return this._html;},querySelectorAll(){return [];},setAttribute(k,v){this[k]=v;}};}
global.document={getElementById:id=>nodes[id]??(nodes[id]=fake(id))};
global.window={scrollTo(){},scrollY:0};
function verify(){
    assert.equal(DATA.cases.length,152);
    assert.equal(DATA.cases.filter(c=>c.group==='Core').length,152);
    assert.equal(DATA.cases.filter(c=>c.group==='Control').length,0);
    assert.equal(DATA.theme_definitions.length,43);
    assert(!el('themeMetrics').innerHTML.includes('Matched-control accuracy'));
    assert(!el('themeMetrics').innerHTML.includes('NaN'));
    assert.equal(DATA.pair_results.length,0);
    assert(!el('reviewGroups').innerHTML.includes('Archive'));
    for(const c of DATA.cases) {
        openRelated(c.key);
        assert.equal(current.key,c.key);
        assert.equal(c.decisions.length,8);
        assert(el('table').innerHTML.includes('class="board"'));
        assert(el('content').innerHTML.includes('Official evaluation'));
        assert(!el('content').innerHTML.includes('Earlier experiment'));
        if(c.nagashi_branches) assert(el('content').innerHTML.includes('Nagashi Mangan · native settlement audit'));
        step=1;drawStep();
        step=c.events.length-1;drawStep();
        assert.equal(reveal,false);
    }
    console.log('All 152 scenario boards, replay steps, and official result panels rendered.');
}
(async()=>{const instrumented=script.replace('initReview();','initReview();\n('+verify.toString()+')();').replace('document.getElementById("themeMetrics").textContent="Viewer load failed: "+e.message;','throw e;'); await eval(instrumented);})().catch(error=>{console.error(error);process.exitCode=1;});
