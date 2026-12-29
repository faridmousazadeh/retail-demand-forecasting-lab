(function(root,factory){const m=factory();if(typeof module==='object'&&module.exports)module.exports=m;else root.RetailModel=m})(typeof globalThis!=='undefined'?globalThis:this,function(){
"use strict";
const finite=x=>typeof x==='number'&&Number.isFinite(x);
const expected=['sku_index','day_of_week','month','day_of_month','lag_1','lag_7','lag_14','lag_28','rolling_mean_7','rolling_mean_28','rolling_std_7','rolling_std_28'];
function validateArtifact(m){
 if(!m||m.schema_version!==1||m.model_type!=='gradient_boosting_regressor'||!Array.isArray(m.feature_names)||m.feature_names.join('|')!==expected.join('|')||!finite(m.initial_prediction)||!finite(m.learning_rate)||m.learning_rate<=0||!Array.isArray(m.trees)||!m.trees.length||m.clip_min!==0||!Array.isArray(m.sku_metadata)||!m.sku_metadata.length)throw Error('Unsupported or invalid model artifact');
 for(const t of m.trees){
   const n=t.children_left?.length;
   if(!n||!['children_left','children_right','feature','threshold','value'].every(k=>Array.isArray(t[k])&&t[k].length===n))throw Error('Malformed tree arrays');
   for(let i=0;i<n;i++){
    const l=t.children_left[i],r=t.children_right[i];if(!finite(t.value[i])||!finite(t.threshold[i]))throw Error('Invalid tree numeric field');
    if(l===-1&&r===-1)continue;
    if(!Number.isInteger(l)||!Number.isInteger(r)||l<=i||r<=i||l>=n||r>=n||!Number.isInteger(t.feature[i])||t.feature[i]<0||t.feature[i]>=expected.length)throw Error('Invalid tree topology');
   }
 }
 return m;
}
function validateFeatures(m,features){
 if(!Array.isArray(features)||features.length!==expected.length||features.some(x=>!finite(x)))throw Error('All 12 features must be finite numeric values.');
 const [sku,day,month,dom]=features;
 if(!Number.isInteger(sku)||!m.sku_metadata.some(s=>s.sku_index===sku)||!Number.isInteger(day)||day<0||day>6||!Number.isInteger(month)||month<1||month>12||!Number.isInteger(dom)||dom<1||dom>31)throw Error('Invalid product or calendar feature.');
 for(let k=4;k<features.length;k++){if(features[k]<0||features[k]>10000000||!finite(Math.fround(features[k])))throw Error('History values must be nonnegative and no greater than 10,000,000.');}
 for(let k=4;k<=7;k++)if(!Number.isInteger(features[k]))throw Error('Lagged units must be whole numbers.');
 return features;
}
function predict(m,features){
 const x=validateFeatures(m,features).map(Math.fround);let y=m.initial_prediction;
 for(const t of m.trees){let i=0;while(t.children_left[i]!==-1)i=x[t.feature[i]]<=t.threshold[i]?t.children_left[i]:t.children_right[i];y+=m.learning_rate*t.value[i]}
 return Math.max(m.clip_min,y);
}
function validateReplay(m,d){
 if(!d||d.schema_version!==1||!Array.isArray(d.rows)||!d.rows.length||!Array.isArray(d.skus))throw Error('No verified holdout rows.');
 const seen=new Set();for(const r of d.rows){const key=r.date+'|'+r.sku_index;if(seen.has(key)||!/^[0-9]{4}-[0-9]{2}-[0-9]{2}$/.test(r.date)||!Number.isInteger(r.actual)||r.actual<0||!finite(r.prediction)||r.prediction<0||!finite(r.baseline)||r.baseline<0||r.features[0]!==r.sku_index)throw Error('Invalid or duplicate holdout row.');validateFeatures(m,r.features);seen.add(key)}return d;
}
function recalc(rows,key='prediction'){const n=rows.length;if(!n)return null;let ae=0,se=0,bias=0,actual=0,prediction=0;for(const r of rows){const e=r[key]-r.actual;ae+=Math.abs(e);se+=e*e;bias+=e;actual+=r.actual;prediction+=r[key]}return {n,mae:ae/n,rmse:Math.sqrt(se/n),wape_pct:actual?100*ae/actual:null,bias_pred_minus_actual:bias/n,actual_units:actual,predicted_units:prediction}}
function rangeFlags(m,x,refs){if(!Array.isArray(refs))return [];return refs.flatMap(r=>{const i=m.feature_names.indexOf(r.feature);if(i<0||!finite(r.reference_min)||!finite(r.reference_max))return [];return x[i]<r.reference_min||x[i]>r.reference_max?[{feature:r.feature,value:x[i],min:r.reference_min,max:r.reference_max}]:[]})}
return {expected,validateArtifact,validateFeatures,predict,validateReplay,recalc,rangeFlags};
});
