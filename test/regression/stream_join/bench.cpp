#include "Vstream_join.h"
#include "verilated.h"
#include <array>
#include <cstdint>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <string>

static constexpr unsigned Bound = _BOUND_, ResetActive = _RESET_ACTIVE_;
static constexpr unsigned Failure = _FAILURE_;
static constexpr bool Completes = _COMPLETE_, Subtract = _SUBTRACT_;
static constexpr std::array<unsigned,3> Depths{{_DEPTHS_}}, ExpectedPush{{_PUSHES_}},
    ExpectedPop{{_POPS_}}, ExpectedMemory{{_MEMORIES_}};
struct Action { unsigned port, index; };
static constexpr std::array<Action,_ACTION_COUNT_> Actions{{_ACTIONS_}};
struct Gate {
    const char *name;
    CData *permission, *sv, *sr, *dv, *dr;
    IData *data;
    bool source_held=false, downstream_held=false, closed=false;
    uint32_t held_source=0, held_downstream=0;
    unsigned delay=0, transfers=0, stalls=0;
};
struct Memory {
    const char *name;
    CData *qv, *qr, *sv, *sr, *write, *be;
    IData *addr, *wdata, *rdata;
    bool pending=false, held=false, stop_request=false, stop_response=false;
    unsigned requests=0, responses=0, req_delay=0, resp_delay=0, next_response_delay=0;
    uint32_t address=0, word=0, answer=0, held_address=0, held_word=0;
    unsigned held_write=0, held_be=0;
};

struct Bench {
    Vstream_join d;
    std::array<Gate,8> gates{{_GATES_}};
    std::array<Memory,3> memories{{
        {"left", &d.mem_left_req_valid, &d.mem_left_req_ready, &d.mem_left_resp_valid, &d.mem_left_resp_ready,
         &d.mem_left_write, &d.mem_left_be, &d.mem_left_addr, &d.mem_left_wdata, &d.mem_left_rdata},
        {"right", &d.mem_right_req_valid, &d.mem_right_req_ready, &d.mem_right_resp_valid, &d.mem_right_resp_ready,
         &d.mem_right_write, &d.mem_right_be, &d.mem_right_addr, &d.mem_right_wdata, &d.mem_right_rdata},
        {"destination", &d.mem_destination_req_valid, &d.mem_destination_req_ready, &d.mem_destination_resp_valid, &d.mem_destination_resp_ready,
         &d.mem_destination_write, &d.mem_destination_be, &d.mem_destination_addr, &d.mem_destination_wdata, &d.mem_destination_rdata}
    }};
    std::array<CData*,3> counts{{&d.tap_A_count,&d.tap_B_count,&d.tap_C_count}},
        push_signal{{&d.tap_A_push,&d.tap_B_push,&d.tap_C_push}},
        pop_signal{{&d.tap_A_pop,&d.tap_B_pop,&d.tap_C_pop}};
    std::array<std::array<uint32_t,4>,3> words{};
    std::array<std::deque<uint32_t>,3> queues;
    std::array<unsigned,3> pushes{}, pops{}, full{}, empty{};
    unsigned cycle=0, seed=0, rng=1, parent_cursor=0, phase=0, child_cursor=0;
    unsigned admissions=0, retirements=0, completed=0, fast=0, delayed=0, memory_stalls=0, top_stalls=0;
    bool active=false, randomized=false, top_held=false;
    uint32_t held_result=0;

    void check(bool okay, const std::string &why) const {
        if (!okay) throw std::runtime_error("seed="+std::to_string(seed)+" cycle="+std::to_string(cycle)+": "+why);
    }
    uint32_t next() { rng=rng*1664525u+1013904223u; return rng; }
    bool resetting() const { return d.rst==ResetActive; }
    uint32_t result(unsigned index) const {
        return Subtract ? words[0][index]-words[1][index] : words[0][index]+words[1][index];
    }
    void settle() {
        for (auto &g:gates) *g.permission=!g.closed && !g.delay;
        for (auto &m:memories) {
            *m.qr=!resetting() && !m.pending && !m.stop_request && !m.req_delay;
            *m.sv=!resetting() && m.pending && !m.stop_response && !m.resp_delay;
            *m.rdata=*m.sv ? m.answer : 0xabad1deau;
        }
        d.clk=0; d.eval();
        for (unsigned port=0;port<3;++port) {
            auto &m=memories[port];
            if (!resetting() && !m.pending && *m.qv && *m.qr && !m.stop_response && !m.next_response_delay) {
                check(*m.addr<4,"same-edge memory address out of range");
                *m.sv=1; *m.rdata=port==2 ? 0 : words[port][*m.addr];
            }
        }
        d.eval();
    }
    void tick() {
        settle();
        std::array<unsigned,3> old{};
        std::array<bool,3> push{},pop{};
        for (unsigned p=0;p<3;++p) old[p]=*counts[p];
        if (resetting()) {
            check(!d.req_ready && !d.resp_valid,"reset exposed top handshake");
            for (auto &g:gates) check(!*g.dv && !*g.sr,"reset exposed gate transfer");
            for (auto &m:memories) check(!*m.qv && !*m.sr,"reset exposed memory effect");
            for (unsigned p=0;p<3;++p) check(!*push_signal[p] && !*pop_signal[p],"reset exposed FIFO effect");
        } else {
            if (d.req_valid && d.req_ready) { check(!active && !admissions,"overlapping admission"); active=true; ++admissions; }
            unsigned outstanding=0;
            for (auto &m:memories) outstanding+=m.pending;
            check(outstanding<=1,"parent overlapped source-ordered memory transactions");
            for (unsigned port=0;port<3;++port) {
                auto &m=memories[port];
                bool request=*m.qv && *m.qr, response=*m.sv && *m.sr;
                if (m.held) check(*m.qv && *m.addr==m.held_address && *m.wdata==m.held_word &&
                                 *m.write==m.held_write && *m.be==m.held_be,"unaccepted memory request changed");
                m.held=*m.qv && !*m.qr; m.held_address=*m.addr; m.held_word=*m.wdata;
                m.held_write=*m.write; m.held_be=*m.be; memory_stalls+=m.held;
                check(!response || m.pending || request,"unsolicited memory completion");
                if (request) {
                    check(active && !m.pending && !outstanding && parent_cursor<Actions.size(),"extra/overlapping memory request");
                    const auto action=Actions[parent_cursor];
                    check(action.port==port && action.index==*m.addr && *m.be==15 && *m.write==(port==2),"memory source order/payload incorrect");
                    check(phase==(port==2 ? 1u : 0u),"memory bypassed blocking stream effect");
                    if (port==2) check(*m.wdata==result(action.index),"output store has wrong paired payload");
                    m.address=*m.addr; m.word=*m.wdata; m.answer=port==2 ? 0 : words[port][m.address];
                    m.pending=true; m.resp_delay=m.next_response_delay; ++m.requests; phase=2; ++outstanding;
                    if (response) ++fast;
                }
                if (response) {
                    check(*m.rdata==m.answer,"response data changed while pending");
                    if (!request) ++delayed;
                    if (port==2) { words[2][m.address]=m.word; ++parent_cursor; phase=0; }
                    else phase=3;
                    m.pending=false; ++m.responses; --outstanding;
                    m.req_delay=randomized ? next()%32 : 0;
                    m.next_response_delay=randomized ? next()%32 : 0;
                } else {
                    if (!request && m.resp_delay) --m.resp_delay;
                    if (!request && m.req_delay) --m.req_delay;
                }
                check(m.requests>=m.responses && m.requests-m.responses<=1,"memory capacity/exactly-once failure");
                // A write is visible only after its completion edge.
                for (unsigned index=m.responses;port==2 && index<4;++index)
                    check(words[2][index]==0xc0ffee00u+index,"write became visible before acknowledgement");
            }
            if (*gates[1].sv) check(gates[0].transfers==1 && gates[1].transfers==0,
                                   "child response lacked a prior-edge outstanding request");
            for (auto &g:gates) {
                bool source=*g.sv && *g.sr, downstream=*g.dv && *g.dr;
                check(source==downstream,std::string(g.name)+" gate hid a transfer");
                if (g.source_held) check(*g.sv && *g.data==g.held_source,std::string(g.name)+" source offer changed");
                if (g.downstream_held) check(*g.dv && *g.data==g.held_downstream,std::string(g.name)+" exposed offer changed");
                g.source_held=*g.sv && !*g.sr; g.downstream_held=*g.dv && !*g.dr;
                g.held_source=g.held_downstream=*g.data; g.stalls+=g.source_held;
                if (source) { check(active,"gate transferred outside activation"); ++g.transfers; g.delay=randomized ? next()%32 : 0; }
                else if (g.delay) --g.delay;
            }
            check(gates[0].transfers<=1 && gates[1].transfers<=gates[0].transfers,"child request/response replay");
            for (unsigned port=0;port<3;++port) {
                auto &writer=gates[2+2*port], &reader=gates[3+2*port];
                push[port]=*push_signal[port]; pop[port]=*pop_signal[port];
                check(push[port]==bool(*writer.sv && *writer.sr) && pop[port]==bool(*reader.sv && *reader.sr),"FIFO/gate acceptance disagreement");
                check(old[port]==queues[port].size() && old[port]<=Depths[port],"FIFO occupancy incorrect");
                if (push[port]) {
                    check(old[port]<Depths[port] && pushes[port]<4,"full FIFO accepted replacement or extra token");
                    uint32_t expected=port==2 ? result(pushes[port]) : words[port][pushes[port]];
                    check(*writer.data==expected,"FIFO push reordered/crossed/changed payload");
                    if (port<2) {
                        check(parent_cursor<Actions.size() && Actions[parent_cursor].port==port &&
                              Actions[parent_cursor].index==pushes[port] && phase==3,"parent push bypassed its load/source order");
                        ++parent_cursor; phase=0;
                    } else {
                        check(child_cursor%3==2 && child_cursor/3==pushes[2],"child output bypassed unmatched input");
                        ++child_cursor;
                    }
                    queues[port].push_back(*writer.data); ++pushes[port];
                }
                if (pop[port]) {
                    check(old[port]>0 && !queues[port].empty(),"empty FIFO bypass/fabricated read");
                    check(*reader.data==queues[port].front(),"FIFO pop lost/reordered token");
                    if (port<2) {
                        check(gates[0].transfers==1 && child_cursor%3==port && child_cursor/3==pops[port],"child pairing order changed");
                        ++child_cursor;
                    } else {
                        check(parent_cursor<Actions.size() && Actions[parent_cursor].port==2 &&
                              Actions[parent_cursor].index==pops[2] && phase==0,"parent drained output out of source order");
                        phase=1;
                    }
                    queues[port].pop_front(); ++pops[port];
                }
                full[port]+=old[port]==Depths[port] && *writer.sv && !*writer.sr;
                empty[port]+=old[port]==0 && *reader.dr && !*reader.dv;
            }
            if (*gates[1].sv) check(gates[0].transfers==1 && child_cursor==3*Bound && d.tap_response_data==Bound,
                                   "child completed before every paired output or returned wrong count");
            if (top_held) check(d.resp_valid && d.result==held_result,"held top response changed");
            top_held=d.resp_valid && !d.resp_ready; held_result=d.result; top_stalls+=top_held;
            if (d.resp_valid) {
                check(Completes && active && parent_cursor==Actions.size() && gates[1].transfers==1 &&
                      child_cursor==3*Bound && d.result==Bound && !outstanding,"premature/fabricated top completion");
                check(!d.req_ready,"completed active transaction admitted more work");
                for (auto &q:queues) check(q.empty(),"top completed with residual FIFO token");
                if (d.resp_ready) { active=false; ++retirements; }
            }
        }
        d.clk=1; d.eval(); d.clk=0; d.eval(); ++cycle;
        for (unsigned port=0;port<3;++port)
            check(*counts[port]==(resetting() ? 0 : old[port]+unsigned(push[port])-unsigned(pop[port])),"FIFO edge update incorrect");
    }
    template<class P> void wait(P predicate, const char *why, unsigned limit=8000) {
        settle(); for (unsigned i=0;!predicate() && i<limit;++i) { tick(); settle(); } check(predicate(),why);
    }
    void reset() {
        d.rst=ResetActive; d.req_valid=1; d.resp_ready=1; tick(); tick();
        for (auto &q:queues) q.clear();
        active=top_held=false; admissions=retirements=parent_cursor=phase=child_cursor=0; pushes={}; pops={};
        for (auto &g:gates) { g.source_held=g.downstream_held=g.closed=false; g.delay=g.transfers=0; }
        for (auto &m:memories) {
            m.pending=m.held=m.stop_request=m.stop_response=false;
            m.requests=m.responses=m.req_delay=m.resp_delay=m.next_response_delay=0;
        }
        d.rst=1-ResetActive; d.req_valid=d.resp_ready=0; settle();
        check(d.req_ready && !d.resp_valid,"reset failed to restore idle");
    }
    void begin(unsigned current_seed, bool random=false, unsigned vector=0) {
        seed=current_seed; rng=seed ? seed : 1; randomized=random;
        check(!active && !d.resp_valid,"new invocation before retirement");
        words[0]=vector==1 ? std::array<uint32_t,4>{0xffffffffu,0,0xfffffff0u,0x80000000u} : std::array<uint32_t,4>{7,3,11,5};
        words[1]=vector==1 ? std::array<uint32_t,4>{2,1,0x30,0x80000001u} : std::array<uint32_t,4>{2,13,17,19};
        if (vector==2) for (unsigned p=0;p<2;++p) for (auto &word:words[p]) word=next();
        for (unsigned i=0;i<4;++i) words[2][i]=0xc0ffee00u+i;
        admissions=retirements=parent_cursor=phase=child_cursor=0; pushes={}; pops={}; top_held=false;
        for (auto &q:queues) { check(q.empty(),"new activation retained token"); }
        for (auto &g:gates) { g.transfers=0; g.source_held=g.downstream_held=false; g.delay=random ? next()%32 : 0; }
        for (auto &m:memories) {
            check(!m.pending,"new invocation retained memory owner"); m.requests=m.responses=0; m.held=false;
            m.req_delay=random ? next()%32 : 0; m.next_response_delay=random ? next()%32 : 0; m.resp_delay=0;
        }
        d.req_valid=1; d.resp_ready=0; wait([&](){return d.req_ready;},"top not ready"); tick(); d.req_valid=0; settle();
    }
    void finish() {
        wait([&](){return d.resp_valid;},"join workload did not complete");
        d.req_valid=1; for (unsigned i=0;i<32;++i) tick(); d.req_valid=0;
        d.resp_ready=1; tick(); d.resp_ready=0; settle();
        check(retirements==1 && d.req_ready && !d.resp_valid,"response did not retire exactly once"); ++completed;
        for (unsigned i=0;i<4;++i) check(words[2][i]==(i<Bound ? result(i) : 0xc0ffee00u+i),"stored output/canary mismatch");
        std::cout<<"RESULT"; for (auto &bank:words) for (uint32_t word:bank) std::cout<<' '<<word;
        std::cout<<' '<<Bound<<'\n';
    }
    void positive() {
        begin(1,false,0); finish(); begin(2,false,1); finish();
        for (unsigned s=1;s<=16;++s) for (unsigned repeat=0;repeat<2;++repeat) { begin(s,true,2); finish(); }
        for (unsigned boundary=0;boundary<8;++boundary) {
            if (!Bound && boundary>=2) continue;
            gates[boundary].closed=true; begin(100+boundary);
            wait([&](){return bool(*gates[boundary].sv);},"directed stream/call stall unreachable");
            for (unsigned i=0;i<32;++i) tick(); gates[boundary].closed=false; finish();
        }
        if (Bound) {
            for (unsigned port=0;port<3;++port) for (bool pending:{false,true}) {
                auto &m=memories[port]; m.stop_request=!pending; m.stop_response=pending; begin(200+port*2+pending);
                wait([&](){return pending ? m.pending : bool(*m.qv);},"directed memory stall unreachable");
                for (unsigned i=0;i<32;++i) tick();
                if (port==2) check(words[2][0]==0xc0ffee00u,"unacknowledged store changed memory");
                m.stop_request=m.stop_response=false; finish();
            }
            // Cancel before child admission while a real owner FIFO is full.
            gates[0].closed=true; begin(300);
            wait([&](){return (*counts[0] || *counts[1]) && *gates[0].sv;},"queued reset phase missing");
            reset(); begin(301); finish();
            // Child admitted, but its first A operand is still unaccepted.
            gates[3].closed=true; begin(304);
            wait([&](){return gates[0].transfers==1 && *gates[3].sv && !pops[0];},"first-input reset phase missing");
            for (unsigned i=0;i<32;++i) tick(); reset(); begin(305); finish();
            // Retain A0 while B0 is withheld, then cancel the partial pair.
            gates[5].closed=true; begin(302);
            wait([&](){return pops[0]==1 && !pops[1];},"partial-pair reset phase missing");
            for (unsigned i=0;i<32;++i) tick(); reset(); begin(303); finish();
            // Both inputs are held, but the paired C word cannot transfer.
            gates[6].closed=true; begin(306);
            wait([&](){return pops[0]==1 && pops[1]==1 && *gates[6].sv && !pushes[2];},"held-output reset phase missing");
            for (unsigned i=0;i<32;++i) tick(); reset(); begin(307); finish();
            // Cancel a pending memory read and write before acknowledgement.
            for (unsigned port:{0u,2u}) {
                memories[port].stop_response=true; begin(310+port);
                wait([&](){return memories[port].pending;},"pending memory reset phase missing");
                if (port==2) check(words[2][0]==0xc0ffee00u,"pending store became visible");
                reset(); begin(320+port); finish();
            }
        }
        gates[1].closed=true; begin(330); wait([&](){return bool(*gates[1].sv);},"held child response missing");
        for (unsigned i=0;i<32;++i) tick(); reset(); begin(331); finish();
        begin(332); wait([&](){return d.resp_valid;},"held top response missing"); reset(); begin(333); finish();
        check(gates[0].stalls>=32 && gates[1].stalls>=32 && top_stalls>=32,"call/top stall coverage missing");
        if (Bound) {
            check(fast && delayed && memory_stalls>=32,"memory latency/request-stall coverage missing");
            for (unsigned b=2;b<8;++b) check(gates[b].stalls>=32,"stream boundary stall coverage missing");
        }
        std::cout<<"COVERAGE completed="<<completed<<" fast="<<fast<<" delayed="<<delayed<<" memory_stalls="<<memory_stalls<<'\n';
    }
    void negative() {
        for (unsigned repeat=0;repeat<2;++repeat) {
            begin(400+repeat,repeat==1,repeat);
            for (unsigned i=0;i<4000;++i) tick();
            check(active && !d.resp_valid && !d.req_ready && gates[0].transfers==1 && !gates[1].transfers,"negative case fabricated completion");
            std::cout<<"BLOCKED";
            for (unsigned p=0;p<3;++p) {
                check(pushes[p]==ExpectedPush[p] && pops[p]==ExpectedPop[p] && queues[p].size()==ExpectedPush[p]-ExpectedPop[p],"wrong blocked stream prefix");
                check(memories[p].requests==ExpectedMemory[p] && memories[p].responses==ExpectedMemory[p] && !memories[p].pending,"wrong blocked memory prefix");
                std::cout<<' '<<pushes[p]<<' '<<pops[p]<<' '<<queues[p].size()<<' '<<memories[p].requests<<' '<<memories[p].responses;
            }
            for (unsigned i=0;i<4;++i) check(words[2][i]==(i<ExpectedPop[2] ? result(i) : 0xc0ffee00u+i),"negative output/canary mismatch");
            if (Failure==1) check(*gates[7].dr && !*gates[7].dv && *gates[5].dr && !*gates[5].dv,
                                   "underfed case missed its empty B/C waits");
            if (Failure==2) check(*gates[4].sv && !*gates[4].sr && *gates[3].dr && !*gates[3].dv,
                                   "input-order case missed its full B/empty A waits");
            if (Failure==3) check(*gates[2].sv && !*gates[2].sr && *gates[6].sv && !*gates[6].sr,
                                   "output-full case missed its full A/C waits");
            std::cout<<'\n'; reset();
        }
    }
    void run() {
        d.clk=0; d.rst=1-ResetActive; d.req_valid=d.resp_ready=0; reset();
        if (Completes) positive(); else negative();
        d.final(); std::cout<<"stream join checks passed\n";
    }
};
int main(int argc,char **argv) {
    Verilated::commandArgs(argc,argv);
    try { Bench bench; bench.run(); }
    catch (const std::exception &error) { std::cerr<<error.what()<<'\n'; return 1; }
}
