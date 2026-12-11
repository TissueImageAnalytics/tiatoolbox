.. highlight:: shell

.. _installation:

Installation
************

Prerequisites
=============

The prerequisites for TIAToolbox installation are OpenSlide binaries and OpenJPEG version 2.3.0 or above. Please follow the instructions below to install the prerequisite software according to your platform.

The `Rust <https://rust-lang.org/tools/install/>`_ compiler is optional but recommended when installing from source. If it is available, faster Rust implementations of some utilities are built; otherwise TIAToolbox falls back to slower NumPy implementations.

Linux (Ubuntu)
--------------

On Linux, the prerequisite software can be installed using the following command:

.. code-block:: console

    $ apt-get -y install libopenjp2-7-dev libopenjp2-tools sqlite3 libsqlite3-0
    $ curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh  # optional: Rust compiler

The same command is used when working on the Colab or Kaggle platforms. When working on Google Colab, the following packages should be removed **before** installing TIAToolbox, as they conflict and may produce an error message:

.. code-block:: console

    $ pip uninstall -y datascience albumentations

Windows (10+)
-------------

On Windows, ``OpenJPEG`` and ``SQLite`` can be installed using the following ``conda`` command:

.. code-block:: console

    C:\> conda install -c conda-forge openjpeg sqlite

Rust compiler (optional)
^^^^^^^^^^^^^^^^^^^^^^^^

In order to use the Rust modules in TIAToolbox, you will need to install a Rust runtime. Follow the instructions on the `Rust install <https://rust-lang.org/tools/install/>`_ page to download and install the Rust compiler.

If a Rust runtime is not installed, the corresponding Rust module will fall back to its Python implementation and will show a warning in the console.

macOS
-----

On macOS, there are two popular package managers, `homebrew`_ and `macports`_.

.. _homebrew: https://brew.sh/
.. _macports: https://www.macports.org/

Homebrew
^^^^^^^^

.. code-block:: console

    $ brew install openjpeg sqlite

MacPorts
^^^^^^^^

.. code-block:: console

    $ port install openjpeg sqlite

Rust compiler (optional)
^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: console

    $ curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

Installing Stable Release
=========================

Please note that TIAToolbox is tested for Python versions 3.12, 3.13, 3.14 and 3.15. For the full range of supported Python versions, please refer to the package metadata (for example, the ``python_requires`` setting in ``setup.py`` or ``pyproject.toml``)

Recommended
-----------

To install TIAToolbox, run this command in your terminal after you have installed the prerequisite software:

.. code-block:: console

    $ pip install tiatoolbox

This is the preferred method to install TIAToolbox, as it will always install the most recent stable release.

Upgrade
-------

To upgrade an existing version of TIAToolbox to the latest stable release, run this command in your terminal:

.. code-block:: console

    $ pip install --ignore-installed --upgrade tiatoolbox

Without Dependencies
--------------------

If you already have a Python environment set up with all the prerequisite software and dependencies installed and you would like to keep the existing versions of these dependencies, run this command in your terminal:

.. code-block:: console

    $ pip install --no-deps tiatoolbox

Optional Model Dependencies
---------------------------

Some models rely on packages that are not installed by default. These are declared as optional extras and imported lazily, so a standard installation of TIAToolbox works without them.

The available extras are:

* DeepSpot-M: ``deepspotm``

Install one by naming it in brackets:

.. code-block:: console

    $ pip install "tiatoolbox[<extra>]"

If you don't have `pip`_ installed, this `Python installation guide`_ can guide you through the process.

.. _pip: https://pip.pypa.io
.. _Python installation guide: http://docs.python-guide.org/en/latest/starting/installation/

Alternative Methods
===================

Using Anaconda
--------------

After installing `Anaconda <https://docs.anaconda.com/anaconda/install/index.html>`_ (or `miniconda <https://docs.conda.io/en/latest/miniconda.html>`_ / `mamba <https://mamba.readthedocs.io/en/latest/user_guide/mamba.html#mamba-vs-conda-clis>`_), you can install TIAToolbox using the following command:

.. code-block:: console

    $ conda install -c conda-forge tiatoolbox

or

.. code-block:: console

    $ mamba install tiatoolbox

An alternate way to install using conda on Windows could be to install it in `WSL2 with CUDA support <https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl>`_. Depending on your hardware and workload, WSL2 may offer improved performance for some Python workflows, and therefore we **recommend** this option.

Using uv
--------

`uv <https://docs.astral.sh/uv/>`_ is a Python package and project manager. First, install uv by following the `official installation guide <https://docs.astral.sh/uv/getting-started/installation/#installing-uv>`_ for your platform (macOS, Linux, and Windows).

**End-user installation**

Create a virtual environment and install the latest stable release from PyPI:

.. code-block:: console

    $ uv venv
    $ source .venv/bin/activate   # Linux/macOS
    $ .venv\Scripts\activate      # Windows
    $ uv pip install tiatoolbox

To upgrade an existing installation to the latest stable release:

.. code-block:: console

    $ uv pip install --upgrade tiatoolbox

To include one of the optional extras listed above:

.. code-block:: console

    $ uv pip install "tiatoolbox[<extra>]"

**Development setup (from source)**

Clone the repository and create a virtual environment with all development dependencies:

.. code-block:: console

    $ git clone https://github.com/TissueImageAnalytics/tiatoolbox.git
    $ cd tiatoolbox
    $ uv sync --extra dev
    $ source .venv/bin/activate   # Linux/macOS
    $ .venv\Scripts\activate      # Windows

On CPU-only machines (no CUDA GPU):

.. code-block:: console

    $ uv sync --extra dev --index pytorch-cpu=https://download.pytorch.org/whl/cpu

From Sources
------------

The sources for TIAToolbox can be downloaded from the `GitHub repo`_.

You can either clone the public repository:

.. code-block:: console

    $ git clone https://github.com/TissueImageAnalytics/tiatoolbox.git

Or download the `tarball`_:

.. code-block:: console

    $ curl -OJL https://github.com/TissueImageAnalytics/tiatoolbox/tarball/master

Once you have a copy of the source, you can install it with:

.. code-block:: console

    $ pip install .

To build the faster Rust implementations, install the Rust compiler (see Prerequisites) first.

.. _GitHub repo: https://github.com/TissueImageAnalytics/tiatoolbox.git
.. _tarball: https://github.com/TissueImageAnalytics/tiatoolbox/tarball/master

Using Docker
------------

To run TIAToolbox in an isolated environment, use our `Docker image <https://github.com/tissueimageanalytics/tiatoolbox-docker/pkgs/container/tiatoolbox>`_. We host different Dockerfiles in our GitHub repository `tiatoolbox-docker <https://github.com/TissueImageAnalytics/tiatoolbox-docker>`_. Please report any issues related to the Docker image in the repository `tiatoolbox-docker <https://github.com/TissueImageAnalytics/tiatoolbox-docker>`_.

After `installing Docker <https://docs.docker.com/get-docker/>`_ (or Docker Desktop), you can use our TIAToolbox image in three different ways.

Use the Pre-Built Docker Image
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

TIAToolbox provides pre-built Docker containers which can be downloaded using the instructions below:

1. Pull the Image From GitHub Container Registry:

.. code-block:: console

    $ docker pull ghcr.io/tissueimageanalytics/tiatoolbox:latest

2. Use the Pre-Built Docker Image as a Base Image in a Dockerfile:

.. code-block:: dockerfile

    FROM ghcr.io/tissueimageanalytics/tiatoolbox:latest

Build the Image Locally
^^^^^^^^^^^^^^^^^^^^^^^

1. Navigate to the Dockerfile that you want to use, based on the Python version and Operating System that you prefer.

2. Build the Docker image:

.. code-block:: console

    $ docker build -t <IMAGE_NAME> .

3. Check that the image has been created:

.. code-block:: console

    $ docker images

4. Deploy the image as a Docker container:

.. code-block:: console

    $ docker run -it --rm --name <CONTAINER_NAME> <IMAGE_NAME>

5. Connect to the running container:

.. code-block:: console

    $ docker exec -it <CONTAINER_NAME> bash

To add your own script and run it through the Docker container, first copy your script into the Docker environment and then execute it:

.. code-block:: dockerfile

    COPY /path/to/<script>.py .
    CMD ["python3", "<script>.py"]
