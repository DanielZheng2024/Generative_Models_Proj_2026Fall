"""Invoke the pinned GenEval scorer with the verified local OpenCLIP checkpoint."""
import functools
import os
import runpy
import sys

import open_clip

scorer = sys.argv[1]
sys.argv = sys.argv[1:]
open_clip.create_model_and_transforms = functools.partial(
    open_clip.create_model_and_transforms, cache_dir=os.environ["GENEVAL_CLIP_CACHE"]
)
runpy.run_path(scorer, run_name="__main__")
