const assert=require('node:assert')
const script=require('fs').readFileSync('index.html','utf8').split('<script>')[1].split('</script>')[0]
const fields={}
global.document={getElementById(id){return fields[id]??={value:'',files:[],hidden:true,scrollIntoView(){},setAttribute(){}}}}
const get=document.getElementById
let calls=[]
global.fetch=async(path,opt)=>{
 if(path=='/write'){
 const tag=[opt.body.get('letters'),opt.body.get('words'),opt.body.get('intensity'),opt.body.get('smoothness')].join(',')
 calls.push(tag)
 await new Promise(r=>setTimeout(r,350))
 return new Response(tag)
 }
 return new Response('image',{headers:{'X-Pages':'2'}})
}
const blobs={}
URL.createObjectURL=b=>{const key=Math.random().toString();blobs[key]=b;return key}
URL.revokeObjectURL=key=>delete blobs[key]
const sleep=n=>new Promise(r=>setTimeout(r,n))
;(async()=>{
 new Function(script)()
 get('words').value='hello'
 get('reset').onclick()
 await sleep(80)
 for(let i=1;i<15;i++){get('letters').value=i;get('letters').oninput()}
 get('wordGap').value=12;get('wordGap').oninput()
 get('intensity').value=135;get('intensity').oninput()
 assert.equal(get('inkValue').textContent,'135%')
 get('smoothness').value=80;get('smoothness').oninput()
 assert.equal(get('smoothValue').textContent,'80%')
 await sleep(420)
 assert(get('save').hidden)
 await sleep(400)
 assert.deepEqual(calls,['0,6,100,55','14,12,135,80'])
 assert.equal(await blobs[get('save').href].text(),'14,12,135,80')
 await get('next').onclick()
 assert.equal(get('counter').textContent,'Page 2 of 2')
 get('reset').onclick()
 await sleep(500)
 assert.equal(await blobs[get('save').href].text(),'0,6,100,55')
 console.log('Rapid input, stale response, navigation and reset passed')
})()
