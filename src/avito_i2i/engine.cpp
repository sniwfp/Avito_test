// Streaming retrieval and feature extraction, C++17. Each task owns a disjoint
// (microcategory, region) universe. No cross-fold state or external model inputs.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
constexpr int DAY=86400, H=3600;
struct Row {
    int cat,reg,loc,id,user,t,ev,lo,hi;
    bool operator<(const Row& b)const {
        return tie(cat,reg,user,t,id,ev)<tie(b.cat,b.reg,b.user,b.t,b.id,b.ev);
    }
};
static_assert(sizeof(Row)==36);
struct Act {int user,t,i,ev;};
struct Edge {int to; float vv=0,vf=0,vc=0,norm=0;};
struct Item {
    int id,loc,first=INT32_MAX,last=INT32_MIN, users=0;
    int n[3]={},week[3]={},day[3]={},six[3]={},hour[3]={};
    float pop=0,trend=0;
    bool ready=false;
    vector<int> pos;
    vector<Edge> edges;
};
struct Hist {
    int views=0,fav=0,msg=0,last=INT32_MIN,first=INT32_MAX,recent=0;
};
struct Query {
    int user,anchor,t,idx,begin,end;
    vector<int> target;
};
struct Candidate {
    int i;
    float rrf=0,anchor=0,sim=0,mx=0,raw=0,fav=0,msg=0,nseed=0;
    int rank[8]={};
};
struct Counts {long long all=0,positive=0,truth=0,rows=0,empty=0;};
using Table=unordered_map<int,int>;
using Cache=unordered_map<int,vector<int>>;
struct TemporalSnapshot {
    int d,T,k;
    vector<Item> items;
    Table index;
    vector<Act> a;
    vector<Query> queries;
    vector<int> popular,trending;
    Cache local;
    Counts &counts;
    ostream& out;

    int ensure(const Row& r){
        auto [it,added]=index.emplace(r.id,items.size());
        if(added) items.push_back(Item{r.id,r.loc});
        return it->second;
    }
    void prepare(const Row* rows,int n) {
        // The caller supplies one group's rows. Only prefix events can create
        // items in backtests. A future contact can never add a candidate.
        if(!d) for(int j=0;j<n;j++) if(rows[j].ev==-2) ensure(rows[j]);
        for(int j=0;j<n;j++){
            auto &r=rows[j];
            if(r.ev<0 || r.t>=T) continue;
            int i=d?ensure(r):index.at(r.id);
            a.push_back({r.user,r.t,i,r.ev});
        }
        // Query generation is independent of the future. Labels are joined
        // afterwards solely to skip evaluation of requests with zero IDCG.
        int p=0;
        for(int start=0;start<n;){
            int end=start+1;
            while(end<n && rows[end].user==rows[start].user) ++end;
            int u=rows[start].user, b=p;
            while(p<int(a.size()) && a[p].user==u) ++p;
            Query q{u,-1,0,-1,b,p,{}};
            if(d){
                for(int z=p-1;z>=b && a[z].t>=T-6*H;--z)
                    if(a[z].ev==0){q.anchor=a[z].i; q.t=a[z].t; break;}
            }else{
                for(int z=start;z<end;z++) if(rows[z].ev==-1){
                    q.anchor=index.at(rows[z].id); q.idx=rows[z].lo; q.t=rows[z].t;
                }
            }
            if(q.anchor>=0){
                counts.all++;
                if(d) for(int z=start;z<end;z++){
                    const Row& r=rows[z];
                    if(r.ev!=2 || r.t<T || r.t>=T+DAY) continue;
                    auto it=index.find(r.id);
                    if(it==index.end()||it->second==q.anchor) continue;
                    int c=it->second;
                    bool old=false;
                    for(int l=b;l<p;l++) if(a[l].i==c && a[l].ev==2) old=true;
                    if(!old && find(q.target.begin(),q.target.end(),c)==q.target.end()) q.target.push_back(c);
                }
                if(!q.target.empty()) {counts.positive++; counts.truth+=q.target.size();}
                if(!d || !q.target.empty()) queries.push_back(std::move(q));
            }
            start=end;
        }
    }
    void aggregates(){
        for(int p=0;p<int(a.size());p++){
            auto [u,t,i,e]=a[p]; auto& x=items[i];
            if(x.pos.empty() || a[x.pos.back()].user!=u) ++x.users;
            x.pos.push_back(p); x.first=min(x.first,t); x.last=max(x.last,t);
            x.n[e]++; if(t>=T-7*DAY) x.week[e]++;
            if(t>=T-DAY) x.day[e]++;
            if(t>=T-6*H) x.six[e]++;
            if(t>=T-H) x.hour[e]++;
        }
        for(int i=0;i<int(items.size());++i){
            auto& x=items[i];
            auto utility=[](int* n){return n[0]+4.f*n[1]+14.f*n[2];};
            x.pop=utility(x.day)+0.22f*utility(x.week)+0.025f*utility(x.n)+1.4f*utility(x.six);
            x.trend=utility(x.hour)*2+utility(x.six)+utility(x.day)*0.15f;
            x.trend/=powf(3+utility(x.week),0.37f);
            local[x.loc].push_back(i); popular.push_back(i);
        }
        trending=popular;
        auto by_pop=[&](int i,int j){
            auto& x=items[i]; auto& y=items[j];
            return tie(x.pop,x.id)>tie(y.pop,y.id);
        };
        auto by_trend=[&](int i,int j){
            auto& x=items[i]; auto& y=items[j];
            return tie(x.trend,x.id)>tie(y.trend,y.id);
        };
        auto top=[](auto& ids,auto cmp){
            int n=min<int>(ids.size(),600);
            partial_sort(ids.begin(),ids.begin()+n,ids.end(),cmp);
        };
        top(popular,by_pop); top(trending,by_trend);
        for(auto& [l,v]:local) top(v,by_pop);
    }
    // Lazy graph over prefix postings. Deduplicate by (source, destination, user).
    vector<Edge>& graph(int src){
        Item& s=items[src];
        if(s.ready) return s.edges;
        s.ready=true;
        struct Stat {int u=0; float v=0,f=0,c=0; Edge e;};
        unordered_map<int,Stat> m;
        for(int p:s.pos){
            auto [u,t,i,ev]=a[p];
            if(ev==2) continue;
            for(int j=max(0,p-10);j<int(a.size()) && j<=p+60;++j){
                auto [v,tt,k,e]=a[j];
                if(v!=u){if(j>p)break; continue;}
                if(tt-t>DAY) break;
                if(k==i) continue;
                if(e==0 && (abs(tt-t)>1800 || abs(j-p)>10)) continue;
                if(e!=0 && (j<=p || tt==t)) continue;
                auto& z=m[k];
                if(z.u!=u){z.u=u;z.v=z.c=z.f=0;}
                float w=1.f/sqrtf(abs(j-p))*expf((t-T)/(14.f*DAY));
                float& prev=e==0?z.v:e==1?z.f:z.c;
                float& total=e==0?z.e.vv:e==1?z.e.vf:z.e.vc;
                if(w>prev){total+=w-prev;prev=w;}
            }
        }
        for(auto& [i,z]:m){
            auto e=z.e;
            e.to=i; e.norm=(e.vv+2*e.vf+5*e.vc)/sqrtf((2.f+s.users)*(2.f+items[i].users));
            s.edges.push_back(e);
        }
        int n=min<int>(s.edges.size(),120);
        partial_sort(s.edges.begin(),s.edges.begin()+n,s.edges.end(),[&](auto& x,auto& y){
            return x.norm!=y.norm?x.norm>y.norm:items[x.to].id>items[y.to].id;});
        s.edges.resize(n);
        return s.edges;
    }
    void query(const Query& q);
};
void TemporalSnapshot::query(const Query& q){
    unordered_map<int,Hist> hist;
    unordered_map<int,float> geo;
    vector<int> seeds{q.anchor};
    int location=items[q.anchor].loc, nmsg=0, nf=0;
    for(int p=q.end-1;p>=q.begin;p--){
        auto [u,t,i,e]=a[p];
        auto& h=hist[i];
        if(h.last==INT32_MIN && seeds.size()<6 && i!=q.anchor) seeds.push_back(i);
        h.last=max(h.last,t); h.first=min(h.first,t);
        h.views+=e==0; h.fav+=e==1; h.msg+=e==2; h.recent+=t>=T-6*H;
        nf+=e==1; nmsg+=e==2;
        geo[items[i].loc]+=(1+2*e)/(1.f+(T-t)/float(DAY));
    }
    int home=location; float best=0,gsum=0;
    for(auto [l,w]:geo){
        if(w>best || (w==best && l>home)){home=l; best=w;}
        gsum+=w;
    }
    auto ok=[&](int i){
        auto it=hist.find(i); return i!=q.anchor && (it==hist.end()||!it->second.msg);
    };
    unordered_map<int,Candidate> pool;
    pool.reserve(600);
    auto add=[&](int i)->Candidate& {return pool.try_emplace(i,Candidate{i}).first->second;};
    auto source=[&](const vector<int>& ids,int r,int lim,float weight){
        int rank=0;
        for(int i:ids){
            if(!ok(i)) continue;
            auto& c=add(i);
            c.rank[r]=++rank; c.rrf+=weight/(20+rank);
            if(rank==lim) break;
        }
    };
    source(popular,0,250,0.8f);
    source(local.at(location),1,120,1.5f);
    if(home!=location) source(local.at(home),2,80,1.1f);
    source(trending,3,100,1.f);
    vector<int> seen,favorites;
    for(auto& [i,h]:hist) if(ok(i)){
        seen.push_back(i); if(h.fav) favorites.push_back(i);
    }
    auto by_time=[&](int i,int j){
        return tie(hist.at(i).last,items[i].id)>tie(hist.at(j).last,items[j].id);
    };
    sort(seen.begin(),seen.end(),by_time);
    sort(favorites.begin(),favorites.end(),by_time);
    source(seen,4,50,5.f); source(favorites,5,30,5.f);
    for(size_t p=0;p<seeds.size();++p){
        float w=1.f/sqrtf(1+p);
        for(auto& e:graph(seeds[p])) if(ok(e.to)){
            auto& c=add(e.to);
            if(!p) c.anchor=e.norm;
            c.sim+=w*e.norm; c.mx=max(c.mx,e.norm);
            c.raw+=w*e.vv; c.fav+=w*e.vf; c.msg+=w*e.vc; c.nseed++;
        }
    }
    vector<int> nearby,contact;
    for(auto& [i,c]:pool){
        if(c.sim>0) nearby.push_back(i);
        if(c.msg>0) contact.push_back(i);
    }
    sort(nearby.begin(),nearby.end(),[&](int i,int j){
        return tie(pool.at(i).sim,items[i].id)>tie(pool.at(j).sim,items[j].id);
    });
    sort(contact.begin(),contact.end(),[&](int i,int j){
        return tie(pool.at(i).msg,items[i].id)>tie(pool.at(j).msg,items[j].id);
    });
    source(nearby,6,150,2.f); source(contact,7,100,2.f);
    // Deterministic completion (even if every high-popularity item is blocked).
    if(int(pool.size())<k){
        for(int i:popular){if(ok(i)) add(i); if(int(pool.size())>=k) break;}
    }
    vector<Candidate*> top;
    for(auto& [i,c]:pool) top.push_back(&c);
    int size=min<int>(k,top.size());
    partial_sort(top.begin(),top.begin()+size,top.end(),[&](auto x,auto y){
        return tie(x->rrf,items[x->i].id)>tie(y->rrf,items[y->i].id);
    });
    int header[]={q.user,items[q.anchor].id,q.idx,int(q.target.size()),size};
    out.write((char*)header,sizeof(header));
    counts.rows+=size;
    if(!size) counts.empty++;
    for(int r=0;r<size;r++){
        const auto& c=*top[r]; int i=c.i;
        const auto& x=items[i];
        auto it=hist.find(i); Hist h=it==hist.end()?Hist{}:it->second;
        int label=find(q.target.begin(),q.target.end(),i)!=q.target.end();
        int key[]={x.id,label};
        out.write((char*)key,sizeof(key));
        float f[64]; int j=0;
        auto emit=[&](float v){f[j++]=v;};
        emit(c.rrf); emit(r+1);
        int sources=0;
        for(int rank:c.rank){emit(rank);sources+=rank>0;}
        emit(sources);
        emit(c.anchor);emit(c.sim);emit(c.mx);emit(c.raw);emit(c.fav);emit(c.msg);emit(c.nseed);
        emit(x.loc==location);emit(x.loc==home);
        emit(geo.count(x.loc)?geo.at(x.loc)/max(0.00001f,gsum):0.f);
        emit(h.views);emit(h.fav);emit(h.recent);
        emit(h.last==INT32_MIN?-1:T-h.last);
        emit(h.last==INT32_MIN?-1:h.last-h.first);
        emit(h.last==INT32_MIN?0:h.last-q.t);
        emit(q.end-q.begin);emit(hist.size());emit(nmsg);emit(nf);emit(T-q.t);
        emit(geo.size());emit(items.size());
        emit(x.users); emit(x.pop);emit(x.trend);
        emit(x.users?T-x.first:-1);emit(x.users?T-x.last:-1);
        for(auto p:{x.n,x.week,x.day,x.six,x.hour}) for(int z=0;z<3;z++) emit(p[z]);
        emit((x.n[2]+0.2f)/(x.n[0]+10));emit((x.n[1]+0.8f)/(x.n[0]+10));
        emit((x.day[2]+0.2f)/(x.day[0]+10));emit((x.day[1]+0.8f)/(x.day[0]+10));
        emit((x.six[0]+1.f)/(x.week[0]+28.f));emit(x.n[0]/(x.users+1.f));
        if(j!=60) throw runtime_error("feature layout mismatch "+to_string(j));
        out.write((char*)f,j*sizeof(float));
    }
}

int main(int argc,char** argv){
    if(argc!=6) {cerr<<"engine input output first_day last_day k\n";return 2;}
    int lo=stoi(argv[3]),hi=stoi(argv[4]),k=stoi(argv[5]);
    if(lo<0 || hi>14 || lo>hi || k<1 || (lo==0 && hi!=0)) return 2;
    ifstream in(argv[1],ios::binary|ios::ate);
    if(!in || in.tellg()%sizeof(Row)) throw runtime_error("bad packed input");
    vector<Row> rows(in.tellg()/sizeof(Row));
    in.seekg(0);
    if(!in.read((char*)rows.data(),rows.size()*sizeof(Row))) throw runtime_error("short read");
    rows.erase(remove_if(rows.begin(),rows.end(),[&](const Row& r){
        return lo==0?r.hi!=0:r.hi<lo || r.lo>hi;
    }),rows.end());
    sort(rows.begin(),rows.end());
    map<int,ofstream> files; map<int,Counts> stats;
    for(int d=lo;d<=hi;d++){
        files[d].exceptions(ios::failbit|ios::badbit);
        files[d].open(string(argv[2])+"."+to_string(d),ios::binary);
    }
    vector<Row> part;
    for(size_t b=0;b<rows.size();){
        size_t end=b+1;
        while(end<rows.size() && rows[end].cat==rows[b].cat && rows[end].reg==rows[b].reg) ++end;
        for(int d=lo;d<=hi;d++){
            part.clear(); bool possible=false;
            for(size_t j=b;j<end;j++){
                auto& r=rows[j];
                if(d && (r.lo>d || r.hi<d || r.t>=(-d+1)*DAY)) continue;
                if(d?(r.ev==2 && r.t>=-d*DAY):r.ev==-1) possible=true;
                part.push_back(r);
            }
            // Always count historical queries, even where there are no labels.
            if(!d && !possible) continue;
            TemporalSnapshot snap{d,-d*DAY,k,{},{},{},{},{},{},{},stats[d],files[d]};
            snap.prepare(part.data(),part.size());
            if(snap.queries.empty()) continue;
            snap.aggregates();
            for(auto& q:snap.queries) snap.query(q);
        }
        b=end;
    }
    for(auto& [d,s]:stats) cout<<d<<" "<<s.all<<" "<<s.positive<<" "<<s.truth<<" "<<s.rows<<" "<<s.empty<<"\n";
}
