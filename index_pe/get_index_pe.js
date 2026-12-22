(async () => {
  // Right Horizons - downloads P/E + index level history for 19 NSE indices into ONE file (index_pe_all.json)
  const NAMES = [["NIFTY 50"],["NIFTY 100"],["NIFTY MIDCAP 150"],["NIFTY SMALLCAP 250"],["NIFTY 500"],["NIFTY CAPITAL MARKETS"],["NIFTY FINANCIAL SERVICES"],["NIFTY REALTY"],
    ["NIFTY INDIA DEFENCE"],["NIFTY PHARMA"],["NIFTY HEALTHCARE INDEX","NIFTY HEALTHCARE"],["NIFTY METAL"],["NIFTY IT"],["NIFTY AUTO"],["NIFTY POWER"],["NIFTY FMCG"],
    ["NIFTY CAPITAL GOODS","NIFTY INDIA CAPITAL GOODS"],["NIFTY CPSE"],["NIFTY INDIA UTILITIES","NIFTY UTILITIES"]];
  const START = 2005, MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const fmt = d => String(d.getDate()).padStart(2, "0") + "-" + MON[d.getMonth()] + "-" + d.getFullYear();
  const pdate = s => { const m = String(s).trim().match(/^(\d{1,2})[ -]([A-Za-z]{3})[ -](\d{4})/); return m ? new Date(Date.UTC(+m[3], MON.indexOf(m[2][0].toUpperCase() + m[2].slice(1, 3).toLowerCase()), +m[1])) : null; };
  async function call(ep, name, a, b){
    const body = JSON.stringify({cinfo: "{'name':'" + name + "','startDate':'" + fmt(a) + "','endDate':'" + fmt(b) + "','indexName':'" + name + "'}"});
    for(let k = 0; k < 3; k++){
      try{
        const r = await fetch("/Backpage.aspx/" + ep, {method: "POST", headers: {"Content-Type": "application/json; charset=UTF-8", "X-Requested-With": "XMLHttpRequest"}, body});
        const j = await r.json(); const d = j.d; return typeof d === "string" ? JSON.parse(d) : (d || []);
      }catch(e){ await sleep(1500); }
    }
    return null;
  }
  const out = {updated: new Date().toISOString().slice(0, 10), series: {}}, today = new Date();
  for(const cands of NAMES){
    let done = false;
    for(const name of cands){
      const pe = {}, px = {};
      for(let y = START; y <= today.getFullYear(); y += 4){
        const a = new Date(y, 0, 1), b = new Date(Math.min(y + 3, today.getFullYear()), 11, 31);
        for(const [ep, store, keys] of [["getpepbHistoricalDataDBtoString", pe, ["pe","P/E","PE"]], ["getHistoricaldatatabletoString", px, ["CLOSE","Close"]]]){
          const rows = await call(ep, name, a, b); await sleep(300);
          (rows || []).forEach(r => { const d = pdate(r.DATE || r.HistoricalDate || r.Date || ""); let v = null; for(const k of keys) if(r[k] != null){ v = parseFloat(String(r[k]).replace(/,/g, "")); break; } if(d && v) store[d.toISOString().slice(0, 10)] = v; });
        }
      }
      const ds = Object.keys(pe).sort();
      console.log(name + ": " + ds.length + " P/E days");
      if(ds.length > 100){
        const wk = {}; ds.forEach(d => { const t = new Date(d); const k = d.slice(0, 4) + "-" + Math.floor((Date.UTC(t.getUTCFullYear(), t.getUTCMonth(), t.getUTCDate()) - Date.UTC(t.getUTCFullYear(), 0, 1)) / 6048e5); wk[k] = d; });
        const D = Object.values(wk).sort();
        out.series[cands[0]] = {name_used: name, d: D, pe: D.map(d => pe[d]), px: D.map(d => px[d] != null ? px[d] : null)};
        done = true; break;
      }
    }
    if(!done) console.warn("NO DATA for " + cands[0]);
  }
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(out)], {type: "application/json"})); a.download = "index_pe_all.json"; document.body.appendChild(a); a.click();
  console.log("DONE - file index_pe_all.json downloaded (" + Object.keys(out.series).length + " indices)");
})();
