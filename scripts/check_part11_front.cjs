const fs=require("node:fs");
const assert=require("node:assert/strict");
const ref=value=>({value});
const deferred=()=>{let resolve,reject;const promise=new Promise((res,rej)=>{resolve=res;reject=rej});return {promise,resolve,reject}};
const tick=()=>new Promise(r=>setImmediate(r));
(async()=>{
for(const lang of ["zh","en"]){
 const text=fs.readFileSync("src/"+lang+"/part11-project/frontend.md","utf8");
 const blocks=[...text.matchAll(/\x60{3}javascript\n(.*?)\n\x60{3}/gs)].map(m=>m[1].replace(/^import .*/gm,'').replace(/^export /gm,'').replace("import.meta.env.VITE_API_URL","''"));
 for(const b of blocks)new Function(b);
 function run(partial,obj,names){
   return new Function(...Object.keys(obj),blocks.find(b=>b.includes(partial))+"\nreturn {"+names+"}")(...Object.values(obj));
 }
 const profile=deferred();
 const api={post:async()=>({data:{access_token:'A'}}),get:()=>profile.promise,defaults:{headers:{common:{}}}};
 const {useAuthStore}=run("defineStore(",{ref,computed:f=>({get value(){return f()}}),defineStore:(_,fn)=>fn,api},"useAuthStore");
 const store=useAuthStore();
 const logged=store.login("x","y");
 await tick();
 assert.equal(api.defaults.headers.common.Authorization,'Bearer A');
 assert.equal(store.isAuthenticated.value,false);
 profile.resolve({data:{user_id:77}});
 assert(await logged);
 assert(store.isAuthenticated.value);
 await store.logout();
 assert(!store.isAuthenticated.value);
 const data={recommendations:[{title:'Orbit'}]};
 const axios={create:opts=>({post:async(path,body)=>{
   assert.equal(opts.baseURL+path,'/api/recommendations/recommend');
   assert.deepEqual(body,{top_k:1,recall_top_k:100});
   return {data};
 }})};
 const {movieApi}=run('axios.create',{axios},"movieApi");
 assert.equal((await movieApi.getRecommendations(1,100))[0].title,'Orbit');
 data.recommendations=[];
 assert.deepEqual(await movieApi.getRecommendations(1,100),[]);
 data.recommendations=null;
 await assert.rejects(movieApi.getRecommendations(1,100));
 let clean,callback,source;
 function watch(s,cb,opts){
    source=s;
    callback=v=>{if(clean)clean();return cb(v,undefined,f=>clean=f)};
    if(opts?.immediate)callback(source());
 }
 const pending=deferred(),auth={isAuthenticated:true,user:{user_id:1}};
 const home=run('const forYouMovies',{ref,watch,useAuthStore:()=>auth,movieApi:{getRecommendations:()=>pending.promise}},"forYouMovies,loadingForYou");
 assert(home.loadingForYou.value);
 auth.isAuthenticated=false;
 await callback(source());
 pending.resolve([1]);
 await tick();
 assert(!home.loadingForYou.value);
 assert.deepEqual(home.forYouMovies.value,[]);
 let timer;
 const cache={s:deferred(),spy:deferred(),error:deferred()};
 const search=run("watch(searchQuery",{ref,watch,setTimeout:(fn,delay)=>{assert.equal(delay,300);timer=fn},clearTimeout:()=>{timer=null},searchApi:{searchMovies:q=>cache[q].promise}},"isSearching,searchResults,searchError");
 callback('s');const slow=timer();
 callback('spy');const fast=timer();
 cache.spy.resolve([2]);await fast;
 cache.s.resolve([1]);await slow;
 assert.deepEqual(search.searchResults.value,[2]);
 assert.equal(search.isSearching.value,false);
 callback('error');const error=timer();
 cache.error.reject(new Error());await error;
 assert(search.searchError.value&&!search.isSearching.value);
 callback('s');assert(timer);
 callback(' ');assert(!timer);
 assert.deepEqual(search.searchResults.value,[]);
 assert(!search.isSearching.value&&!search.searchError.value);
 console.log(lang,blocks.length,'JS blocks, auth, API, home, stale search, errors and clearing passed')
}
})().catch(e=>{console.error(e);process.exitCode=1})
