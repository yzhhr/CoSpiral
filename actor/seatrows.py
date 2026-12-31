"""Actor side of per-seat acting features: decisions where several seats may act get one packed record per seat (each from the seat's OWN calc frame), merged
into the one record the policy acts on and the learner trains on.
  install_host()                      host replies keep their per-seat calc frames: frame.seats = [bytes, ...] in seat order (co-op combat only)
  sr = SeatRows(tok)                  no network, no GPU (client process)
  ex = sr.extra(samples, frames)      samples to pack in addition, with ex.of (decision) and ex.seat; None if no decision has several acting seats
  rows = sr.merge(packer, rb, ex)     rb: RowBatch of ex.samples in the same order -> RowBatch, one record per decision of ex.decisions
A decision in ex.decisions is acted on with its merged record; the record of its TEAM frame is not used."""
import dataclasses, os
import numpy as np
from packrows import RowBatch
import perseat


def install_host():
    os.environ["SPIREHOST_PER_SEAT_CALC"] = "1"  # after rldist.patches.apply, which sets 0; read when a host starts
    import spire.host as SH
    from rldist.seatview import split_payload
    recv = SH.HostProcess.receive
    if getattr(recv, "_seats", False): return

    def receive(self, payload):
        team, ps = split_payload(payload); f = recv(self, team)
        if ps: SEATS[id(f)] = (f, [b.payload for b in ps]); [SEATS.pop(k) for k in list(SEATS)[:-65536]]
        return f
    receive._seats = True; SH.HostProcess.receive = receive


SEATS = {}  # id(frame) -> (frame, per-seat bytes); the frame object is held, so an id cannot be reused while its entry lives


def seats_of(frame):
    e = SEATS.pop(id(frame), None); return None if e is None or e[0] is not frame else e[1]


@dataclasses.dataclass
class Extra:
    samples: list  # isolated per-seat samples
    of: np.ndarray  # decision of each
    seat: np.ndarray
    decisions: np.ndarray  # decisions with several acting seats, ascending
    act: list  # [(seat, SEAT token row), ...] of each of them
    clear: list  # cells dropped in the merge


class SeatRows(perseat.Packer):
    def __init__(self, tok):  # the parts of Packer that need no network
        from spire.schema import G, SeatCol
        from spire.tokenize import Ent
        L = tok.layout; self.tok = tok; self.slots = (int(Ent.SEAT), L.slot(Ent.SEAT, SeatCol.SEAT), L.slot(Ent.SEAT, "acts")); self.dec, self.aseat, self.g_aseat = int(Ent.DECISION), L.slot(Ent.DECISION, G.ACTING_SEAT), int(G.ACTING_SEAT)

    def extra(self, samples, frames):
        """frames: per decision the list of per-seat calc frames (bytes, seat order) or None"""
        from spire.tokenize import SampleBlock
        act = self.acting(SampleBlock.from_samples(list(samples))); dec = [i for i, a in enumerate(act) if len(a) > 1]
        if not dec: return None
        out, of, seat, cl = [], [], [], []
        for i in dec:
            x = samples[i]; ty = np.asarray(x.types)[:int(x.counts[0])]; cl.append([(int(t), 9) for t in np.flatnonzero(ty == self.dec)])
            for s, _ in act[i]:
                f = frames[i]
                if f is not None: y = self.seat_frame(f, s)
                else:
                    import copy
                    y = copy.copy(x); r = np.asarray(x.raw).copy(); r[np.asarray(x.types)[:len(r)] == self.dec, self.aseat] = s; y.raw = r; perseat.STATS["seats without a calc frame"] += 1
                out.append(perseat.isolate(y, s, self.slots)); of.append(i); seat.append(s)
        return Extra(out, np.array(of), np.array(seat), np.array(dec), [act[i] for i in dec], cl)

    @staticmethod
    def merge(front, rb, ex):
        import frontv2
        tc = frontv2.seat_ref_cols(front); t = np.full(2048, -1, np.int32); t[list(tc)] = list(tc.values()); out, j = [], 0
        for a, cl in zip(ex.act, ex.clear): out.append(perseat.merge_c(rb, j, [s for s, _ in a], dict(a), t, front.c_kid0, cl)); j += len(a)
        return RowBatch.concat(out)
