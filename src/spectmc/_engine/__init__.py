"""The transport engine: CUDA kernels compiled at first use (NVRTC), and their host side.

Internal. The public interface is ``spectmc.Simulator`` and ``spectmc.BackProjector``.

    mc.cu       photon transport in a voxel object and through the camera (collimator, cover, crystal, backscatter)
    table.cu    the tabulated camera response: generation and run-time scoring
    engine.py   host side: device tables, launches, accumulation
    table.py    camera tables: binning, generation, cache
    arf.py      an earlier, smaller camera tabulation (kept for the engine's ``camera_model = "arf"``)
    xsdata.py   interaction data and angular normalisations
    physics.py  energy resolution, emission lines, the collimator's hexagonal lattice
    device.py   chooses where the kernels run: nvrtc.py, metal.py or cpu.py, which have one interface
    nvrtc.py    NVRTC and the CUDA driver through ctypes
    metal.py    Apple GPUs: the kernels translated to the Metal Shading Language
    cpu.py      the CPU: the kernels compiled with the system's C++ compiler
"""
