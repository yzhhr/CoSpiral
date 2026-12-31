"""Multi-node wrapper around the released SpireNet PPO stack (py/spire).

learner node: DistSupervisor (spire.train.Supervisor subclass) + learner process + TCP gateway
actor nodes: node agent (rldist.agent) -> local spire actor processes -> TCP -> gateway -> learner shm rings
"""
