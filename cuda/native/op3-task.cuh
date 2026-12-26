// Included by go1.cu. The task owns history; the physics addon owns body and reset rows.
namespace op3 {
constexpr int actions = 20, bodies = 22, frame = 49, observations = 3 * frame, terms = 12;
constexpr double tau = 6.28318530717958647692;
using V = Vec<double>;
using Q = humanoid::Q;
struct Joint { double parent, child, frame[4], home, kp, cap; };
struct Box { double center[3], extent[3]; };
struct Foot { double body, site[3]; Box boxes[2]; };
struct Params {
    ForwardReward forward;
    double dt, episode, actionScale, bound, lower[3], upper[3], zero, hold;
    double kickWait[2], kickDuration[2], kickVelocity[2], noise, clip, fallUp, fallHeight, floor, floorDepth;
    double rewardDt, cap, linearSigma, angularSigma, threshold, units[3], terminationAge, clearance;
    double weights[terms], centers[bodies-1][3];
    Joint joints[actions];
    Foot feet[2];
};
struct Result {
    float observation[observations], finalObservation[observations], reward;
    uint32_t terminated, truncated, steps;
    float scaledTerms[terms], rawTerms[terms], command[3];
};
struct History {
    uint32_t rng, episode, age;
    double command[3], kicks[3], angle[actions], twist[actions], force[actions];
    float last[actions], previous[actions];
    double startX, startZ;
};
struct Buffers {
    unsigned worlds;
    float4* rows;
    float* targets;
    uint32_t* mask;
    float4* reset;
    const float* input;
    Result* result;
    History* history;
    const Params* params;
    const float4* home;
};
__device__ double draw(History& h) { return (hash(h.rng += 0x9e3779b9u) >> 8) * 0x1p-24; }
__device__ double uniform(History& h, double a, double b) { return a + (b-a)*draw(h); }
__device__ void command(History& h, const Params& p) {
    for (int k=0; k<3; ++k) h.command[k] = uniform(h,p.lower[k],p.upper[k]);
    if (draw(h)<p.zero) for (double& v : h.command) v=0;
}
__device__ double sq(double x) { return x*x; }
__device__ double clip(double v, double limit) { return fmin(limit,fmax(-limit,v)); }
__device__ V rotateQ(Q q, V v) {
    const V u{q.x,q.y,q.z};
    return (dot(u,u)+sq(q.w))*v+2.*cross(u,cross(u,v)+q.w*v);
}
__device__ V zup(V v) { return {v.x,-v.z,v.y}; }
struct World {
    const float4* rows;
    const Params& p;
    __device__ float4 lane(int b,int k) const { return rows[b*(bodyStride/4)+k/4]; }
    __device__ Q q(int b) const { const auto v=lane(b,bodyRotation); return {v.x,v.y,v.z,v.w}; }
    __device__ V spin(int b) const { return xyz<double>(lane(b,bodyAngular)); }
    __device__ V lever(int b,V local) const { return rotateQ(q(b),local-vec<double>(p.centers[b-1])); }
    __device__ V point(int b,V local) const { return xyz<double>(lane(b,bodyPosition))+lever(b,local); }
    __device__ V velocity(int b,V local) const {
        return xyz<double>(lane(b,bodyLinear))+cross(spin(b),lever(b,local));
    }
    __device__ Q jointFrame(const Joint& j) const { return {j.frame[0],j.frame[1],j.frame[2],j.frame[3]}; }
    __device__ double twist(const Joint& j) const {
        const auto qa=humanoid::multiply(q(int(j.parent)),jointFrame(j));
        const auto qb=humanoid::multiply(q(int(j.child)),jointFrame(j));
        const auto rel=humanoid::multiply(humanoid::inverse(qa),qb);
        return 2*atan2(rel.w<0 ? -rel.z : rel.z,fabs(rel.w));
    }
    __device__ double rate(const Joint& j) const {
        const auto axis=rotateQ(humanoid::multiply(q(int(j.parent)),jointFrame(j)),V{0,0,1});
        return dot(spin(int(j.child))-spin(int(j.parent)),axis);
    }
    __device__ bool contact(const Foot& f) const {
        for (auto& box : f.boxes) for (int i=0; i<8; ++i) {
            V local=vec<double>(box.center);
            local=local+V{(i&1 ? 1 : -1)*box.extent[0],(i&2 ? 1 : -1)*box.extent[1],
                (i&4 ? 1 : -1)*box.extent[2]};
            const auto v=point(int(f.body),local);
            if (v.y<=0 && v.y>=-p.floorDepth && fabs(v.x)<=p.floor && fabs(v.z)<=p.floor) return true;
        }
        return false;
    }
};
__device__ void reset(Buffers b,unsigned i,History& h,const Params& p) {
    const auto rng=h.rng;
    h={}; h.rng=rng;
    command(h,p);
    h.kicks[0]=uniform(h,p.kickWait[0],p.kickWait[1]);
    h.kicks[1]=uniform(h,p.kickDuration[0],p.kickDuration[1]);
    h.kicks[2]=uniform(h,p.kickVelocity[0],p.kickVelocity[1]);
    for (int k=0; k<actions; ++k) h.angle[k]=p.joints[k].home;
    for (int k=0; k<4*(bodies-1); ++k) b.reset[i*4*(bodies-1)+k]=b.home[k];
    if (p.forward.enabled) {
        const double half = (uniform(h, -p.forward.yawNoise, p.forward.yawNoise) - p.forward.heading) * .5;
        const float4 yaw{0, float(sin(half)), 0, float(cos(half))};
        auto* states = b.reset + i * 4 * (bodies - 1);
        for (int k=0; k<bodies-1; ++k) {
            const auto pos = rotate(yaw, xyz<float>(states[4*k]));
            states[4*k] = word(pos);
            states[4*k+1] = multiply(yaw, states[4*k+1]);
        }
        h.startX = states[0].x; h.startZ = states[0].z;
    }
    b.mask[i]=1;
}
__device__ V gravity(World w) { return zup(rotateQ(w.q(1),V{0,0,1})); }
__device__ V gyro(World w) { return rotateQ(humanoid::inverse(w.q(1)),w.spin(1)); }
__device__ bool observe(World w,History& h,float* out,const float* history) {
    const auto g=gyro(w), up=gravity(w);
    double course[3];
    if (w.p.forward.enabled) {
        const auto facing = rotateQ(w.q(1), V{1,0,0});
        const auto pos = w.point(1,V{});
        const double heading = atan2(facing.z,facing.x) - w.p.forward.heading;
        course[0] = cos(heading); course[1] = sin(heading);
        course[2] = w.p.forward.sideways(pos.x,pos.z,h.startX,h.startZ);
    }
    float frameValues[frame];
    bool sensorInvalid=false;
    for (int k=0; k<frame; ++k) {
        double v;
        if (k<3) v=g[k];
        else if (k<6) v=up[k-3];
        else if (k<9) v=w.p.forward.enabled ? course[k-6] : h.command[k-6];
        else if (k<9+actions) v=h.angle[k-9]-w.p.joints[k-9].home;
        else v=h.last[k-9-actions];
        const double unit = k<3 ? w.p.units[2] : k>=6 && k<9 ? w.p.units[k-6] : 1;
        const double noise = uniform(h,-1,1);
        frameValues[k]=float(clip(v,w.p.clip*unit)+w.p.noise*unit*noise);
        // Clipping can hide a non-finite input, so check before it as well.
        if(w.p.forward.enabled) sensorInvalid |= !isfinite(v) || !isfinite(frameValues[k]);
    }
    for(int k=0;k<2*frame;++k) {
        out[frame+k]=history ? history[k] : 0;
        if(w.p.forward.enabled) sensorInvalid |= !isfinite(out[frame+k]);
    }
    for(int k=0;k<frame;++k) out[k]=frameValues[k];
    return sensorInvalid;
}
__device__ void transition(Buffers b,unsigned i,World w,History& h,Result& out) {
    const auto& p=w.p;
    const auto up=gravity(w), g=gyro(w), v=w.velocity(1,V{});
    const auto local=rotateQ(humanoid::inverse(w.q(1)),v), spin=w.spin(1);
    auto cmd=vec<double>(h.command);
    double headingError=0;
    if (p.forward.race()) {
        const auto facing = rotateQ(w.q(1), V{1,0,0});
        const double heading = headingError = p.forward.relativeHeading(facing.x, facing.z);
        cmd = V{p.forward.target * cos(heading), p.forward.target * sin(heading), 0};
    }
    for(int k=0;k<3;++k) out.command[k]=float(h.command[k]);
    const auto pos = w.point(1,V{});
    const bool invalidHeight=p.forward.enabled && !isfinite(pos.y);
    const bool fallen=p.forward.enabled ? !invalidHeight && pos.y<=p.forward.minimumHeight : up.z<p.fallUp || pos.y<p.fallHeight;
    bool pastJointBound=false;
    const bool lateral=p.forward.outside(p.forward.sideways(pos.x,pos.z,h.startX,h.startZ));
    double t[terms]{}, force2=0, effort=0;
    t[0]=exp(-(sq(cmd.x-local.x)+sq(cmd.y-local.y))/p.linearSigma);
    t[1]=exp(-sq(cmd.z-g.z)/p.angularSigma);
    t[2]=sq(v.y); t[3]=sq(spin.x)+sq(spin.z); t[4]=sq(up.x)+sq(up.y);
    for(int k=0;k<actions;++k) {
        const auto& j=p.joints[k];
        const double twist=w.twist(j);
        h.angle[k]+=remainder(twist-h.twist[k],tau);
        h.twist[k]=twist;
        pastJointBound |= h.angle[k]<-p.bound || h.angle[k]>p.bound;
        const double a=b.input[i*actions+k], f=h.force[k];
        t[5]+=fabs(f); force2+=sq(f);
        t[6]+=sq(a-h.last[k])+sq(a-2.*h.last[k]+h.previous[k]);
        effort+=sq(a);
        t[11]+=fabs(f)*fabs(w.rate(j));
    }
    t[5]+=sqrt(force2);
    t[7]=sqrt(sq(cmd.x/p.units[0])+sq(cmd.y/p.units[1])+sq(cmd.z/p.units[2]))<p.threshold ? effort : 0;
    for(auto& f:p.feet) {
        const auto vel=w.velocity(int(f.body),vec<double>(f.site));
        const double speed2=sq(vel.x)+sq(vel.z);
        if(w.contact(f)) t[9]+=speed2;
        t[10]+=sq(w.point(int(f.body),vec<double>(f.site)).y-p.clearance)*sqrt(sqrt(speed2));
    }
    const bool sensorInvalid=observe(w,h,out.finalObservation,out.observation) || invalidHeight;
    const unsigned done=p.forward.termination(fallen,lateral,pastJointBound || sensorInvalid);
    t[8]=done && h.age<p.terminationAge;
    if (p.forward.enabled) for (int k=0; k<3; ++k) out.command[k] = out.finalObservation[6+k];
    double total=0;
    for(int k=0;k<terms;++k) {
        out.rawTerms[k]=float(t[k]);
        const double scaled=t[k]*p.weights[k]*(k == 0 ? p.forward.linearScale(headingError) : 1.);
        out.scaledTerms[k]=float(scaled); total+=scaled;
    }
    out.reward=float(p.forward.enabled && !p.forward.race() ? p.forward.score(v.x,v.z,!fallen && !sensorInvalid,effort) : fmin(p.cap,fmax(0.,total*p.rewardDt)));
    out.steps=++h.episode;
    out.terminated=done; out.truncated=!done && h.episode>=p.episode;
    if(out.terminated || out.truncated) reset(b,i,h,p);
    else {
        b.mask[i]=0;
        for(int k=0;k<observations;++k) out.observation[k]=out.finalObservation[k];
        for(int k=0;k<actions;++k) { h.previous[k]=h.last[k]; h.last[k]=b.input[i*actions+k]; }
        if(++h.age>=p.hold) { command(h,p); h.age=0; }
    }
}
enum Op { Reset, Control, Transition, Observe };
template<Op op> __global__ void run(Buffers b,uint32_t seed) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=b.worlds) return;
    const World w{b.rows+i*bodies*(bodyStride/4),*b.params};
    auto& h=b.history[i]; auto& out=b.result[i];
    if constexpr(op==Reset) { h={}; h.rng=hash(seed^hash(i)); out={}; reset(b,i,h,w.p); }
    if constexpr(op==Control) for(int k=0;k<actions;++k) {
        const auto& j=w.p.joints[k];
        const float target=float(clip(float(j.home)+float(w.p.actionScale)*b.input[i*actions+k],w.p.bound));
        b.targets[i*actions+k]=target;
        h.force[k]=clip(j.kp*(target-w.twist(j)),j.cap);
    }
    if constexpr(op==Transition) transition(b,i,w,h,out);
    if constexpr(op==Observe) if(b.mask[i]) {
        for(int k=0;k<actions;++k) h.twist[k]=w.twist(w.p.joints[k]);
        observe(w,h,out.observation,nullptr);
    }
}
struct Task {
    Buffers b{};
    Params* params{};
    History* history{};
    float4* home{};
    ~Task() { cudaFree(history); cudaFree(params); cudaFree(home); }
};
napi_value create(napi_env env,napi_callback_info info) {
    size_t argc=6;
    napi_value a[6],out;
    check(napi_get_cb_info(env,info,&argc,a,nullptr,nullptr));
    if(argc!=6) throw std::runtime_error("Expected OP3 pointers, parameters, layouts and reset template");
    field(env,a[2],"stride",sizeof(Result)/4);
    field(env,a[2],"observations",observations);
#define R(k) field(env,a[2],#k,offsetof(Result,k)/4)
    R(observation); R(finalObservation); R(reward); R(terminated); R(truncated); R(steps);
    R(scaledTerms); R(rawTerms); R(command);
#undef R
    field(env,a[3],"stride",sizeof(Params)/8);
#define P(k) field(env,a[3],#k,offsetof(Params,k)/8)
    P(dt); P(episode); P(actionScale); P(bound); P(lower); P(upper); P(zero); P(hold);
    P(forward);
    P(kickWait); P(kickDuration); P(kickVelocity); P(noise); P(clip); P(fallUp); P(fallHeight); P(floor); P(floorDepth);
    P(rewardDt); P(cap); P(linearSigma); P(angularSigma); P(threshold); P(units); P(terminationAge);
    P(clearance); P(weights); P(centers); P(joints); P(feet);
#undef P
    field(env,a[4],"stride",bodyStride);
    field(env,a[4],"bodyCount",bodies);
    field(env,a[4],"position",bodyPosition);
    field(env,a[4],"rotation",bodyRotation);
    field(env,a[4],"linearVelocity",bodyLinear);
    field(env,a[4],"angularVelocity",bodyAngular);
    auto t=std::make_unique<Task>();
    const auto worlds=number(env,prop(env,a[0],"worlds"));
    if(!worlds) throw std::runtime_error("Expected nonzero OP3 world count");
    const auto* p=data(env,a[1],napi_float64_array,sizeof(Params)/8);
    const auto* home=data(env,a[5],napi_float32_array,16*(bodies-1));
    check(cudaMalloc(&t->params,sizeof(Params)));
    check(cudaMalloc(&t->history,size_t(worlds)*sizeof(History)));
    check(cudaMalloc(&t->home,4*(bodies-1)*sizeof(float4)));
    check(cudaMemcpy(t->params,p,sizeof(Params),cudaMemcpyHostToDevice));
    check(cudaMemcpy(t->home,home,4*(bodies-1)*sizeof(float4),cudaMemcpyHostToDevice));
    auto addr=[&](const char* key){return address(env,prop(env,a[0],key));};
    t->b={worlds,reinterpret_cast<float4*>(addr("bodies")),reinterpret_cast<float*>(addr("targets")),
        reinterpret_cast<uint32_t*>(addr("resetMask")),reinterpret_cast<float4*>(addr("resetStates")),
        reinterpret_cast<float*>(addr("actions")),reinterpret_cast<Result*>(addr("results")),t->history,t->params,t->home};
    check(napi_create_external(env,t.get(),[](napi_env,void* p,void*){delete static_cast<Task*>(p);},nullptr,&out));
    t.release();
    return out;
}
napi_value execute(napi_env env,napi_callback_info info) {
    size_t argc=3;
    napi_value a[3];
    check(napi_get_cb_info(env,info,&argc,a,nullptr,nullptr));
    if(argc<2) throw std::runtime_error("Expected OP3 handle and operation");
    void* handle;
    check(napi_get_value_external(env,a[0],&handle));
    auto& t=*static_cast<Task*>(handle);
    auto b=t.b;
    const unsigned blocks=(b.worlds+127)/128;
    switch(number(env,a[1])) {
        case 0:
            if(argc!=3) throw std::runtime_error("Expected OP3 reset seed");
            run<Reset><<<blocks,128,0,cudaStreamLegacy>>>(b,number(env,a[2])); break;
        case 1: run<Control><<<blocks,128,0,cudaStreamLegacy>>>(b,0); break;
        case 2: run<Transition><<<blocks,128,0,cudaStreamLegacy>>>(b,0); break;
        case 3: run<Observe><<<blocks,128,0,cudaStreamLegacy>>>(b,0); break;
        case 4: {
            if(argc!=3) throw std::runtime_error("Expected OP3 diagnostics output");
            std::vector<History> rows(b.worlds);
            check(cudaMemcpy(rows.data(),b.history,rows.size()*sizeof(History),cudaMemcpyDeviceToHost));
            auto* output=static_cast<double*>(data(env,a[2],napi_float64_array,size_t(b.worlds)*6));
            for(unsigned i=0;i<b.worlds;++i) for(int k=0;k<3;++k) {
                output[6*i+k]=rows[i].command[k];
                output[6*i+3+k]=rows[i].kicks[k];
            }
            break;
        }
        case 5: setRaceTarget(env, a[2], &t.params->forward); break;
        default: throw std::runtime_error("Unknown OP3 operation");
    }
    check(cudaGetLastError());
    return a[0];
}
} // namespace op3
