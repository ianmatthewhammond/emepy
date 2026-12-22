=============
API reference
=============

Devices
-------

.. autoclass:: emepy.sections.Block
   :members:

.. autoclass:: emepy.sections.CrossSection
   :members:

.. autoclass:: emepy.device.Port
   :members:

.. autoclass:: emepy.device.Device
   :members:

.. autoclass:: emepy.device.Result
   :members:

Bends
-----

.. autofunction:: emepy.bends.arc

.. autofunction:: emepy.bends.euler

Repeated cells
--------------

.. autofunction:: emepy.periodic.scatter

.. autofunction:: emepy.periodic.bloch

.. autoclass:: emepy.periodic.BlochModes

Solver graphs
-------------

.. autoclass:: emepy.graph.Graph
   :members:

.. autoclass:: emepy.graph.Operation
   :members:

.. autoclass:: emepy.graph.Ref
   :members:

.. autofunction:: emepy.graph.catalog

.. autofunction:: emepy.graph.kinds

.. autofunction:: emepy.graph.register

.. autofunction:: emepy.graph.register_kind

.. autofunction:: emepy.graph.rename

.. autofunction:: emepy.graph.fold_periods

Layouts
-------

.. autofunction:: emepy.layout.from_component

.. autoclass:: emepy.layout.Layout
   :members:

.. autofunction:: emepy.layout.sdict

Gradients and circuits
----------------------

.. autoclass:: emepy.gradient.Scattering
   :members:

.. autofunction:: emepy.gradient.power_gradient

.. autofunction:: emepy.autodiff.scattering_model

.. autofunction:: emepy.autodiff.sax_component

.. autofunction:: emepy.simphony.sampled_model

Agents
------

.. autofunction:: emepy.agent.handle

.. autofunction:: emepy.agent.check

.. autofunction:: emepy.agent.run

Full-vector solvers
-------------------

.. autoclass:: emepy.vector.Vector
   :members:

.. autoclass:: emepy.spectral.Strip
   :members:

Mode
----

.. autoclass:: emepy.mode.Mode
   :members:

EME
---

.. autoclass:: emepy.eme.EME
   :members:

.. autoclass:: emepy.lumerical.LumEME
   :members:

Models 
------

.. autoclass:: emepy.models.Layer
   :members:

ModeSolver
----------

.. autoclass:: emepy.fd.ModeSolver
   :members:

.. autoclass:: emepy.lumerical.MSLumerical
   :members:

.. autoclass:: emepy.fd.MSEMpy
   :members:

Geometry 
--------

EMEPy now offers geometry abstractions that allow users to more easily implement the layers needed for their system. This is currently under development and subject to changing. Check out emepy.geometry.py for more examples available for users. 

.. autoclass:: emepy.geometries.Geometry
   :members:

.. autoclass:: emepy.geometries.Waveguide
   :members:

Monitors
--------

.. autoclass:: emepy.monitors.Monitor
   :members:

Neural Network Acceleration
---------------------------

.. autoclass:: emepy.ann.MSNeuralNetwork
   :members:

.. autoclass:: emepy.ann.ANN
   :members:

.. autoclass:: emepy.ann.Network
   :members:

Tools
-----

EMEPy offers functions to the user that can be called. These are mostly important for the library backend however. 

.. autofunction:: emepy.tools.get_epsfunc

.. autofunction:: emepy.tools.create_polygon

.. autofunction:: emepy.tools.interp

.. autofunction:: emepy.tools.interp1d

.. autofunction:: emepy.tools.into_chunks

.. autofunction:: emepy.tools.from_chunks
