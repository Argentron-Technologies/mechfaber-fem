# Bolts and pins by contact: tried, not taken (2026-12-19)

An attempt to hold `fea`'s bolts and pins by FieldCraft's mortar contact (a steel mating plate
under each bolt with friction and preload, a steel pin in each bore) instead of mechfaber-fem's glued
clamp and compression-only springs. It ran, but too slowly to use: on a 21,000-element bracket
the preload took about 3 minutes, and the service load more than 15 minutes. Discarded:
MechFaber's robot checks (`verify`) hold parts at their ports and never use bolts.

What was learned, for whoever takes it up again:

1. **FieldCraft orders its equations before contact exists.** Two bodies in contact are numbered
   apart, and their interface then fills the factor: 226M entries against 78M without contact,
   28 s per Newton iteration. Ordering on the mesh graph plus, per secondary node, every node of
   the secondary faces round it and of the main faces they are paired with (the reach of its
   weighted gap) took it to 108M entries and 2.7 s.
2. **A part held only by contact floats at zero load.** The first Newton correction moves it by
   10^4 to 10^8 times the scale. Weak springs from every node to the ground (a millionth of
   E x size in total) hold it; starting with FieldCraft's engaged band instead makes the tangent
   inconsistent and Newton converges only linearly.
3. **Friction chatters while the preload's pressure grows from nothing.** Solving the preload
   without friction, then the service step with friction continuing from it (its tangential
   tractions zero), converges quadratically. The service step still needs small increments
   (about 0.02 of the load), each with augmentations: that is what stayed too slow.
4. **Friction on 10-node tetrahedra needs line search**, and a joint must be clamped before it
   is dragged (fcvalid.rs, `fcvalid_friction_and_lift_off`).

If a bolted joint matters for a part (one that may open or slide), the cheaper route is a
preloaded-bolt check in mechfaber-fem's own solver.
