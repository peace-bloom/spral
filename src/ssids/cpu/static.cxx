// Static CPU refactorization using SPRAL's assembly tree, front kernel and solves.
// The plan contains offsets, never pointers into mutable user arrays.
#include "spral_static.h"
#include "spral_ssids.h"
#include "ssids/cpu/cpu_iface.hxx"
#include "ssids/cpu/kernels/ldlt_fixed.hxx"
#include "ssids/cpu/kernels/ldlt_app.hxx"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <utility>
#ifdef ION_OPENBLAS
extern "C" int openblas_get_num_threads(void);
#endif
#include <memory>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" void spral_ssids_static_view(void*,int*,const int**,const int**,const int64_t**,
    const int**,const int64_t**,const int64_t**,const int**);
namespace {
using namespace spral::ssids::cpu;
using std::size_t;
using std::vector;
struct Failure{int rc;};
void require(bool test,int rc=SPRAL_STATIC_ANALYSIS){if(!test)throw Failure{rc};}
size_t plus(size_t a,size_t b){
    constexpr size_t cap=std::numeric_limits<int64_t>::max()/sizeof(double);
    require(a<=cap && b<=cap-a,SPRAL_STATIC_MEMORY);return a+b;
}
struct View {
    void* a=nullptr;
    int nn=0;
    const int *sp=nullptr,*pa=nullptr,*rows=nullptr,*inv=nullptr;
    const int64_t *rp=nullptr,*np=nullptr,*nl=nullptr;
    ~View(){if(a)spral_ssids_free_akeep(&a);}
};
struct Run {int begin,end,to;};
struct Input {int64_t from,to;};
struct Node {
    int m=0,n=0,parent=-1,child=-1,next=-1,level=0;
    size_t f=0,cb=0,rs=0,map=0,runs=0,stop=0,istart=0,iend=0;
    int neg=0; bool hasUpdate=false;
    int q()const{return m-n;}
    size_t size()const{return size_t(q())*q();}
};
struct Stage {
    int first,lanes;  // lane ends in laneEnds, starting at first
};
struct Outcome { int fail=-1,pivot=-1,neg=0; };
struct Plan {
    spral_ssids_static_info stat{};
    int n,bs,threads;
    spral_ssids_schedule_info sched{};
    vector<Stage> stages;
    vector<int> laneEnds;
    vector<Outcome> status;
    bool valid=false;
    vector<int64_t> ptr;
    vector<int> row,orig,childMap,schedule,levelPtr;
    vector<Node> nodes;
    vector<Input> inputs;
    vector<Run> runs;
    vector<double> factors,pool,work,xlocal;
    vector<size_t> lane;
    Plan(int n_,const int64_t* p,const int* r,const int* order,int nemin,int b,int nt)
        : n(n_),bs(b),threads(nt) {
        require(n>0 && n<INT_MAX && p && r && p[0]==0 && p[n]>=n && p[n]<=INT_MAX/2 &&
                nt>0 && nt<=256 && nemin>=1 && bs>=0,SPRAL_STATIC_INVALID);
        vector<int> perm(n),check(n,-1);
        for(int j=0;j<n;++j){
            require(p[j]>=0 && p[j]<p[j+1] && p[j+1]<=p[n] && r[p[j]]==j,SPRAL_STATIC_INVALID);
            for(auto t=p[j]+1;t<p[j+1];++t)require(r[t]>r[t-1] && r[t]<n,SPRAL_STATIC_INVALID);
            if(order){int i=order[j];require(i>=0 && i<n && check[i]<0,SPRAL_STATIC_INVALID);check[i]=j;perm[j]=i;}
        }
        ptr.assign(p,p+n+1);row.assign(r,r+p[n]);
        View v; spral_ssids_options o{};spral_ssids_inform info{};spral_ssids_default_options(&o);
        o.print_level=-1;o.array_base=0;o.ordering=order?0:1;o.scaling=0;o.use_gpu=false;o.nemin=nemin;
        o.small_subtree_threshold=0;o.pivot_method=4;
        spral_numa_region region{1,0,nullptr};
        spral_ssids_analyse_topology(false,n,perm.data(),p,r,nullptr,&v.a,&o,&info,1,&region);
        require(info.flag>=0 && v.a && info.matrix_rank==n);
        spral_ssids_static_view(v.a,&v.nn,&v.sp,&v.pa,&v.rp,&v.rows,&v.np,&v.nl,&v.inv);
        require(v.nn>0 && v.nn<=n && v.sp[0]==1 && v.sp[v.nn]==n+1 && v.np[v.nn]-1==p[n]);
        sched.requested_threads=nt;
#ifdef ION_OPENBLAS
        sched.blas_threads=std::max(1,openblas_get_num_threads());
        threads=std::min(threads,std::max(1,8/sched.blas_threads));
#else
        sched.blas_threads=1;
        threads=std::min(threads,8);
#endif
#ifndef _OPENMP
        threads=1;
#endif
        build(v);
    }
    void build(const View& v){
        int count=v.nn;nodes.resize(count);stat.nodes=count;
        size_t nf=0;int maxLevel=0;
        orig.reserve(v.rp[count]-1);inputs.reserve(row.size());
        for(int j=0;j<count;++j){
            Node& nd=nodes[j];nd.parent=v.pa[j]-1;require(nd.parent>j && nd.parent<=count);
            nd.m=int(v.rp[j+1]-v.rp[j]);nd.n=v.sp[j+1]-v.sp[j];require(nd.m>=nd.n && nd.n>0 && nd.m<=n);
            nd.f=nf;nf=plus(nf,(size_t(nd.m)+2)*nd.n);
            stat.maxfront=std::max(stat.maxfront,nd.m);stat.maxcols=std::max(stat.maxcols,nd.n);
            nd.rs=orig.size();
            for(int k=0;k<nd.m;++k){
                int ri=v.rows[nd.rs+k]-1;require(ri>=0 && ri<n && v.inv[ri]>=1 && v.inv[ri]<=n);
                orig.push_back(v.inv[ri]-1);
            }
            nd.istart=inputs.size();
            for(auto k=v.np[j]-1;k<v.np[j+1]-1;++k){
                auto a=v.nl[2*k]-1,z=v.nl[2*k+1]-1;
                require(a>=0 && a<ptr[n] && z>=0 && z<int64_t(nd.m)*nd.n && z%nd.m>=z/nd.m);
                inputs.push_back({a,z});
            }
            nd.iend=inputs.size();
            if(nd.parent<count){
                auto& par=nodes[nd.parent];nd.next=par.child;par.child=j;
                par.level=std::max(par.level,nd.level+1);maxLevel=std::max(maxLevel,par.level);
            }else require(nd.q()==0);
        }
        // Build a compact child-to-parent map and maximal unit-stride segments.
        vector<int> pos(n,-1);
        for(auto& par:nodes){
            if(par.child<0)continue;
            for(int k=0;k<par.m;++k)pos[orig[par.rs+k]]=k;
            for(int j=par.child;j>=0;j=nodes[j].next){
                Node& ch=nodes[j];ch.map=childMap.size();ch.runs=runs.size();int prev=-2;
                for(int k=0;k<ch.q();++k){
                    int target=pos[orig[ch.rs+ch.n+k]];
                    require(target>=0 && target<par.m && target>prev && orig[par.rs+target]==orig[ch.rs+ch.n+k]);
                    if(target>=par.n)par.hasUpdate=true;
                    childMap.push_back(target);
                    if(target==prev+1)++runs.back().end;else runs.push_back({k,k+1,target});
                    prev=target;
                }
                ch.stop=runs.size();
            }
        }
        stat.contiguous_runs=runs.size();
        sched.tree_height=maxLevel+1;
        planSteps();
        layout();
    }
    static double cost(const Node& f){
        // Sum of squared trailing column lengths plus assembly/dispatch cost.
        double n=f.n,q=f.q();
        return n*(q*q+q*(n+1)+(n+1)*(2*n+1)/6)+4.0*f.m*n+1800.;
    }
    void serialSteps(){
        // The original order is already topological. Keep a single traversal
        // even if a chain spans tens of thousands of fronts.
        schedule.resize(stat.nodes);std::iota(schedule.begin(),schedule.end(),0);
        levelPtr={0,stat.nodes};laneEnds={stat.nodes};stages.push_back({0,1});
        sched.tasks=1;sched.largest_task=stat.nodes;sched.max_lanes=1;
        for(auto& f:nodes)f.level=0;
    }
    void planSteps(){
        const int count=stat.nodes;
        double total=0;int leaves=0;
        for(auto& f:nodes){total+=cost(f);leaves+=f.child<0;}
        // Avoid team startup for small matrices. Contract unary edges and
        // complete small subtrees, but keep large sibling branches independent.
        const double grain=1500000.;
        if(threads==1 || leaves<2 || total<2*grain){serialSteps();return;}
        vector<double> tree(count),weight(count);
        vector<int> owner(count),next(count,-1),tail(count,-1),length(count);
        for(int j=0;j<count;++j){
            const Node& f=nodes[j];tree[j]+=cost(f);
            if(f.parent<count)tree[f.parent]+=tree[j];
        }
        const double cutoff=std::min(4000000.,std::max(grain,total/(threads*12.)));
        for(int j=count-1;j>=0;--j){
            const Node& f=nodes[j];int p=f.parent;
            bool join=p<count && (tree[p]<=cutoff || nodes[nodes[p].child].next<0);
            owner[j]=join?owner[p]:j;
        }
        vector<int> head(count,-1);int maxDepth=0;
        for(int j=0;j<count;++j)nodes[j].level=0;
        for(int j=0;j<count;++j){
            int root=owner[j];weight[root]+=cost(nodes[j]);
            if(head[root]<0)head[root]=j;else next[tail[root]]=j;
            tail[root]=j; ++length[root];
            if(j!=root)continue;
            int p=nodes[j].parent;
            if(p<count){Node& parent=nodes[owner[p]];
                parent.level=std::max(parent.level,nodes[j].level+1);}
            maxDepth=std::max(maxDepth,nodes[j].level);
        }
        vector<vector<int>> tasks(maxDepth+1);
        for(int j=0;j<count;++j)if(owner[j]==j){
            tasks[nodes[j].level].push_back(j);++sched.tasks;
            sched.largest_task=std::max(sched.largest_task,length[j]);
        }
        schedule.reserve(count);levelPtr.push_back(0);
        vector<vector<int>> bins(threads);vector<double> used(threads);
        for(auto& ids:tasks){
            double sum=0,peak=0;
            for(int j:ids){sum+=weight[j];peak=std::max(peak,weight[j]);}
            // Every lane owns a contiguous stream of postordered jobs. Use
            // decreasing-weight assignment for larger jobs. Keep tiny sibling
            // fronts contiguous to avoid interleaving writes to cache lines.
            int width=std::min<int>(threads,ids.size());
            while(width>1 && sum<grain*width)--width;
            if(peak>0.92*sum || (peak>0.85*sum && peak>=16000000.))width=1;
            for(int w=0;w<width;++w){used[w]=0;bins[w].clear();}
            if(width==1)bins[0]=ids;
            else if(peak<0.025*sum/width){
                int w=0;double accum=0;
                for(int j:ids){bins[w].push_back(j);accum+=weight[j];
                    if(w+1<width && accum>=sum*(w+1)/width)++w;}
            }else{
                std::sort(ids.begin(),ids.end(),[&](int a,int b){
                    return weight[a]==weight[b]?a<b:weight[a]>weight[b];});
                for(int j:ids){int w=int(std::min_element(used.begin(),used.begin()+width)-used.begin());
                    bins[w].push_back(j);used[w]+=weight[j];}
            }
            // Adjacent sequential groups have the same owner and need no fence.
            if(width==1 && !stages.empty() && stages.back().lanes==1){
                stages.pop_back();laneEnds.pop_back();levelPtr.pop_back();
            }
            int phase=int(stages.size());
            stages.push_back({int(laneEnds.size()),width});
            sched.max_lanes=std::max(sched.max_lanes,width);
            sched.parallel_stages+=width>1;
            for(int w=0;w<width;++w){
                for(int r:bins[w])for(int j=head[r];j>=0;j=next[j]){
                    nodes[j].level=phase;schedule.push_back(j);
                }
                laneEnds.push_back(int(schedule.size()));
            }
            levelPtr.push_back(int(schedule.size()));
        }
        require(int(schedule.size())==count);
    }
    // Both early and late allocation are legal. A slot consumed within one
    // lane can be reused immediately by that same lane. Cross-lane slots
    // become free only after the entire consuming stage has finished.
    typedef std::multimap<size_t,size_t> Slots;
    size_t allocateSlots(bool reverse,vector<size_t>& offsets){
        Slots available,local,deferred;size_t high=0;
        auto take=[&](int j){
            size_t len=nodes[j].size();if(!len)return;
            auto a=local.lower_bound(len),b=available.lower_bound(len);
            if(a==local.end() && b==available.end()){
                offsets[j]=high;high=plus(high,len);return;
            }
            bool own=a!=local.end() && (b==available.end() || a->first<=b->first);
            auto it=own?a:b;Slots& src=own?local:available;
            offsets[j]=it->second;size_t extra=it->first-len;
            src.erase(it);if(extra)src.emplace(extra,offsets[j]+len);
        };
        for(int g=reverse?stat.levels-1:0;g>=0 && g<stat.levels;g+=reverse?-1:1){
            const Stage& phase=stages[g];
            auto release=[&](int j){
                if(!nodes[j].size())return;
                int p=nodes[j].parent;
                bool own=phase.lanes==1 || (p<stat.nodes && nodes[p].level==nodes[j].level);
                (own?local:deferred).emplace(nodes[j].size(),offsets[j]);
            };
            for(int w=0;w<phase.lanes;++w){
                int lo=w?laneEnds[phase.first+w-1]:levelPtr[g],hi=laneEnds[phase.first+w];
                for(int z=reverse?hi-1:lo;z>=lo && z<hi;z+=reverse?-1:1){
                    int j=schedule[z];
                    if(!reverse)take(j);
                    for(int c=nodes[j].child;c>=0;c=nodes[c].next){
                        if(reverse)take(c);else release(c);
                    }
                    if(reverse)release(j);
                }
                if(phase.lanes==1 && available.empty())available.swap(local);
                else {deferred.insert(local.begin(),local.end());local.clear();}
            }
            if(!deferred.empty()){
                if(available.empty())available.swap(deferred);
                else{available.insert(deferred.begin(),deferred.end());deferred.clear();}
            }
        }
        return high;
    }
    void layout(){
        stat.levels=sched.stages=int(stages.size());
        lane.assign(sched.max_lanes+1,0);status.resize(sched.max_lanes);
        size_t noReuse=0;
        for(int g=0;g<stat.levels;++g){
            const Stage& phase=stages[g];int z=levelPtr[g];
            for(int w=0;w<phase.lanes;++w){
                for(;z<laneEnds[phase.first+w];++z){
                    Node& f=nodes[schedule[z]];noReuse=plus(noReuse,f.size());
                    lane[w+1]=std::max(lane[w+1],std::max(ldlt_fixed_work_size(f.m,f.n,bs),size_t(f.q())*f.n));
                    if(phase.lanes==1 && threads>1 && sched.blas_threads==1 &&
                       (f.n>=512 || (f.q()>=384 && double(f.q())*f.q()*f.n>=4e6))){
                        ++sched.dense_fronts;sched.dense_workers=std::min(4,threads);
                    }
                }
            }
        }
        stat.threads=std::max(sched.max_lanes,sched.dense_workers);
        vector<size_t> forward(stat.nodes),backward(stat.nodes);
        auto a=allocateSlots(false,forward),b=allocateSlots(true,backward);
        const auto& offsets=a<=b?forward:backward;
        for(int j=0;j<stat.nodes;++j)nodes[j].cb=offsets[j];
        size_t poolSize=std::min(a,b);
        require(poolSize<=noReuse,SPRAL_STATIC_INTERNAL);
        for(int w=0;w<sched.max_lanes;++w)lane[w+1]=plus(lane[w],std::max<size_t>(lane[w+1],1));
        size_t nf=nodes.back().f+(size_t(nodes.back().m)+2)*nodes.back().n;
        stat.factor_bytes=nf*8;stat.contribution_bytes=poolSize*8;stat.unshared_bytes=noReuse*8;
        stat.scratch_bytes=plus(lane.back(),stat.maxfront)*8;
        factors.resize(nf);pool.resize(poolSize);work.resize(lane.back());xlocal.resize(stat.maxfront);
    }
    // All child contributions are stored as lower triangles of square tiles.
    // Copy by contiguous runs. No scatter maps or allocations in the hot loop.
    void assemble(Node& f,double* l,double* update){
        for(int i=f.child;i>=0;i=nodes[i].next){
            const Node& c=nodes[i];int q=c.q();size_t start=c.runs;
            for(int j=0;j<q;++j){
                int col=childMap[c.map+j];int shift=col<f.n?0:f.n;
                double* dst=col<f.n?l+size_t(col)*f.m:update+size_t(col-f.n)*f.q();
                const double* src=pool.data()+c.cb+size_t(j)*q;
                while(runs[start].end<=j)++start;
                for(size_t z=start;z<c.stop;++z){
                    const auto& run=runs[z];int a=std::max(j,run.begin);int dest=run.to+(a-run.begin)-shift;
                    for(int u=0;u<run.end-a;++u)dst[dest+u]+=src[a+u];
                }
            }
        }
    }
    int factorOne(Node& f,const double* val,double small,double* scratch,int dense){
        int m=f.m,k=f.n,q=m-k;double* l=factors.data()+f.f;double* d=l+size_t(m)*k;
        double* c=q?pool.data()+f.cb:nullptr;
        std::fill(l,d,0.0);
        bool clear=f.hasUpdate || q<=8;
        if(q && clear)std::fill_n(c,size_t(q)*q,0.0);
        for(size_t j=f.istart;j<f.iend;++j)l[inputs[j].to]=val[inputs[j].from];
        assemble(f,l,c);
        int rc=ldlt_fixed_factor(m,k,l,m,d,scratch,bs,small,k>=512?dense:1);
        if(rc!=k)return rc<0?rc:-1;
        f.neg=0;
        for(int j=0;j<k;++j){
            f.neg+=d[2*j]<0;
            if(q){
                double dj=1.0/d[2*j];
                const double* src=l+size_t(j)*m+k;double* col=scratch+size_t(j)*q;
                for(int i=0;i<q;++i)col[i]=src[i]*dj;
            }
        }
        if(q){
            if(q<=8){
                for(int j=0;j<q;++j)for(int t=0;t<k;++t){
                    const double w=scratch[size_t(t)*q+j];
                    for(int i=j;i<q;++i)c[size_t(j)*q+i]-=l[size_t(t)*m+k+i]*w;
                }
            }else fixed_update(q,q,k,-1.,l+k,m,scratch,q,clear?1.:0.,c,q,dense,true);
        }
        return 0;
    }
    Outcome runLane(int g,int w,const double* val,double small,int dense){
        Outcome out;const int first=stages[g].first;
        int start=w?laneEnds[first+w-1]:levelPtr[g];
        for(int z=start;z<laneEnds[first+w];++z){
            int j=schedule[z];Node& f=nodes[j];int rc=factorOne(f,val,small,work.data()+lane[w],dense);
            if(rc){out.fail=j;out.pivot=-rc-1;break;}
            out.neg+=f.neg;
        }
        return out;
    }
    int refactor(const int64_t* p,const int* r,const double* val,double small,int* negative){
        valid=false;++stat.refactors;stat.failed_node=stat.failed_pivot=-1;stat.negative=0;
        if(negative)*negative=-1;
        if(!p||!r||!val||small<0||!std::isfinite(small))return SPRAL_STATIC_INVALID;
        if(std::memcmp(p,ptr.data(),ptr.size()*sizeof(*p)) || std::memcmp(r,row.data(),row.size()*sizeof(*r)))return SPRAL_STATIC_PATTERN;
        for(size_t i=0;i<row.size();++i)if(!std::isfinite(val[i]))return SPRAL_STATIC_NUMERIC;
        for(int g=0;g<stat.levels;++g){
            const Stage& batch=stages[g];
            if(batch.lanes==1){
                status[0]=runLane(g,0,val,small,sched.dense_workers);
            }else{
                // Logical lanes are independent even with a reduced OMP team.
                // All front-local BLAS calls here use the configured BLAS pool.
                #pragma omp parallel for schedule(static) num_threads(batch.lanes)
                for(int w=0;w<batch.lanes;++w)status[w]=runLane(g,w,val,small,1);
            }
            for(int w=0;w<batch.lanes;++w){
                const Outcome& r=status[w];
                stat.negative+=r.neg;
                if(r.fail>=0){stat.failed_node=r.fail;stat.failed_pivot=r.pivot;return SPRAL_STATIC_NUMERIC;}
            }
        }
        if(negative)*negative=stat.negative;valid=true;++stat.successes;return 0;
    }
    int solve(int nrhs,double* x,int ldx){
        if(!valid)return SPRAL_STATIC_NO_FACTOR;
        if(!x||nrhs<=0||ldx<n)return SPRAL_STATIC_INVALID;
        for(int r=0;r<nrhs;++r){
            double* b=x+size_t(ldx)*r;auto y=xlocal.data();
            for(int i=0;i<n;++i)if(!std::isfinite(b[i]))return SPRAL_STATIC_NUMERIC;
            for(const Node& f:nodes){
                const int* id=orig.data()+f.rs;
                for(int i=0;i<f.m;++i)y[i]=b[id[i]];
                if(f.m<=12){
                    const double* l=factors.data()+f.f;
                    for(int k=0;k<f.n;++k)for(int i=k+1;i<f.m;++i)y[i]-=l[k*f.m+i]*y[k];
                }else ldlt_app_solve_fwd<double>(f.m,f.n,factors.data()+f.f,f.m,1,y,f.m);
                for(int i=0;i<f.m;++i)b[id[i]]=y[i];
            }
            for(int j=stat.nodes-1;j>=0;--j){
                const Node& f=nodes[j];const int* id=orig.data()+f.rs;const double* l=factors.data()+f.f;
                for(int i=0;i<f.m;++i)y[i]=b[id[i]];
                if(f.m<=12){
                    const double* d=l+f.n*f.m;
                    for(int k=f.n-1;k>=0;--k){y[k]*=d[2*k];for(int i=k+1;i<f.m;++i)y[k]-=l[k*f.m+i]*y[i];}
                }else{
                    ldlt_app_solve_diag<double>(f.n,l+size_t(f.n)*f.m,1,y,f.m);
                    ldlt_app_solve_bwd<double>(f.m,f.n,l,f.m,1,y,f.m);
                }
                for(int i=0;i<f.n;++i)b[id[i]]=y[i];
            }
            for(int i=0;i<n;++i)if(!std::isfinite(b[i]))return SPRAL_STATIC_NUMERIC;
        }
        return 0;
    }
};
}
extern "C" int spral_ssids_static_create(int n,const int64_t* ptr,const int* row,const int* order,int nemin,int bs,int nt,void** h){
    if(!h||*h)return SPRAL_STATIC_INVALID;
    try{*h=new Plan(n,ptr,row,order,nemin,bs,nt);return 0;}
    catch(const Failure& e){return e.rc;}catch(const std::bad_alloc&){return SPRAL_STATIC_MEMORY;}catch(...){return SPRAL_STATIC_INTERNAL;}
}
extern "C" int spral_ssids_refactor_static(void* h,const int64_t* ptr,const int* row,const double* val,double small,int* neg){
    if(!h)return SPRAL_STATIC_INVALID;
    try{return static_cast<Plan*>(h)->refactor(ptr,row,val,small,neg);}catch(...){return SPRAL_STATIC_INTERNAL;}
}
extern "C" int spral_ssids_static_solve(void* h,int nrhs,double* x,int ldx){
    if(!h)return SPRAL_STATIC_INVALID;
    try{return static_cast<Plan*>(h)->solve(nrhs,x,ldx);}catch(...){return SPRAL_STATIC_INTERNAL;}
}
extern "C" int spral_ssids_static_get_info(const void* h,spral_ssids_static_info* info){
    if(!h||!info)return SPRAL_STATIC_INVALID;*info=static_cast<const Plan*>(h)->stat;return 0;
}
extern "C" void spral_ssids_static_free(void** h){if(h){delete static_cast<Plan*>(*h);*h=nullptr;}}
extern "C" int spral_ssids_static_get_schedule(const void* h,spral_ssids_schedule_info* info){
    if(!h||!info)return SPRAL_STATIC_INVALID;
    *info=static_cast<const Plan*>(h)->sched;return 0;
}
