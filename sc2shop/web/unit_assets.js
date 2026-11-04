/* Shared unit labels/icons for the shop, offline replay and training dashboard. Assets are installed separately. */
globalThis.Sc2UnitAssets=(()=>{
 const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
 const plain=v=>String(v??'').replace(/<n\s*\/>/gi,'\n').replace(/<[^>]*>/g,'').replace(/\|n/g,'\n');
 const name=(assets,unit)=>plain(assets[unit]?.name||unit).split(/\s*\/{3}\s*/)[0];
 const image=(assets,unit,url=file=>'/assets/'+encodeURIComponent(file))=>{
  const asset=assets[unit],label=name(assets,unit);
  return asset?.file?`<img class="unit-icon" src="${esc(url(asset.file))}" alt="${esc(label)}" decoding="async">`:`<span class="unit-icon unit-icon-missing" aria-label="${esc(label)}">${esc(label.slice(0,2))}</span>`;
 };
 return {name,image};
})();
