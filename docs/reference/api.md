# API

## The camera

```{eval-rst}
.. autoclass:: spectmc.Collimator
.. autoclass:: spectmc.Camera
.. autofunction:: spectmc.energy_resolution
```

## The simulator and its routines

```{eval-rst}
.. autoclass:: spectmc.Simulator
   :members: spectrum, project, build_arf, response, backprojector, project_point, sensitivity, close
.. autoclass:: spectmc.Spectrum
   :members: in_window, source, orders
   :special-members: __getitem__
.. autoclass:: spectmc.Components
   :members: total, shares
   :special-members: __getitem__
.. autoclass:: spectmc.BackProjector
```

## The camera's response

```{eval-rst}
.. autofunction:: spectmc.angular_response
.. autoclass:: spectmc.AngularResponse
   :members:
.. autofunction:: spectmc.psf_kernels
.. autoclass:: spectmc.PSFKernels
```

## Phantoms

```{eval-rst}
.. automodule:: spectmc.phantoms
   :members: Phantom, Sphere, Ellipsoid, Cylinder, Box, Point, Voxels, sphere_in_cylinder, nema_iq, uniform_cylinder, point_sources
```

## Patients

```{eval-rst}
.. autoclass:: spectmc.Patient
   :members: from_hu, from_density, mu, shares
.. autodata:: spectmc.patient.HU_TISSUES
.. autodata:: spectmc.patient.HU_DENSITY
```

## DICOM

```{eval-rst}
.. automethod:: spectmc.Simulator.save_dicom
.. automodule:: spectmc.dicom
   :members: Study, save_projections, save_ct, hu_from_density
```

## Sources

```{eval-rst}
.. autofunction:: spectmc.source
.. autofunction:: spectmc.nuclides
.. autoclass:: spectmc.Source
   :members: from_lines, describe, members, photons_per_decay
```

## Physics data

```{eval-rst}
.. automodule:: spectmc.physics
   :members: elements, element, materials, material, nuclide, register, unregister, compton_energy, compton_angular_pdf, coherent_angular_pdf, xray_probabilities
.. autoclass:: spectmc.physics.Element
.. autoclass:: spectmc.physics.Material
   :members: from_elements, from_tables, mu_mass
.. autofunction:: spectmc.mass_attenuation
.. autofunction:: spectmc.cache_dir
```
