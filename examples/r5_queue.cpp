// Fixed 60 s ticks, 30 s start, 300 s cooldown. Identical FCFS workers.
// A free-time vector replaces individual worker coroutines. Never schedule
// across the next tick: a waiting job can still use a newly launched pod.
#include <algorithm>
#include <array>
extern "C" void replay(int n, const double* events, const int* desired,
                       int floor, double* finish, int* allocated, int* ready){
    std::array<double,32> free_at{};
    int count=0, last_down=-10, k=0;
    for(int m=0; m<110; ++m){
        double now=m*60.;
        int target=std::clamp(desired[m],floor,32);
        if(target<count && m-last_down>=5){
            last_down=m;
            std::sort(free_at.begin(),free_at.begin()+count);
            int idle=std::upper_bound(free_at.begin(),free_at.begin()+count,now)-free_at.begin();
            int remove=std::min(idle,count-target);
            std::move(free_at.begin()+remove,free_at.begin()+count,free_at.begin());
            count-=remove;
        }
        ready[m]=count;
        while(count<target) free_at[count++]=now+30.;
        allocated[m]=count;
        while(k<n && events[2*k]<now+60.){
            auto first=std::min_element(free_at.begin(),free_at.begin()+count);
            double start=std::max({now,*first,events[2*k]});
            if(start>=now+60.) break;
            *first=finish[k]=start+events[2*k+1];
            ++k;
        }
    }
}
