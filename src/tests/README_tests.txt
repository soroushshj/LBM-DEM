Validation scripts of the v27.3 hydraulics (run from this folder, CPU is enough):
  plug.py                      solid plug across a channel: old streaming leaks, wall-film streaming does not (seconds)
  slit.py H tau                slit with a wall deposit film vs the exact Poiseuille result, e.g.  python slit.py 12 1.0   (minutes)
  cyl_independent_halfway_bb.py   independent plain halfway-bounce-back code on a cylinder array (resolution independence)
  film_rock.py rock shape      uniform wall film on a real facies, FDI/PPR with no scaling factor, e.g.  python film_rock.py low_quality circular   (~30 min CPU)
