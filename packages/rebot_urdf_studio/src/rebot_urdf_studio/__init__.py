"""Modular B601-RS URDF/MJCF auto-assembler and cross-engine parity verifier."""

from .mesh_converter import MeshAnalysis, convert_cad_to_stl
from .mjcf_compiler import compile_mjcf_from_urdf
from .parity_verifier import ParityReport, verify_urdf_mjcf_parity
from .profile_sync import BuildResult, build_and_sync_profile
from .registry import WRIST_CAMERAS, ComponentSpec, get_component, list_components
from .urdf_assembler import AssembledModel, assemble_urdf

__all__ = [
    "WRIST_CAMERAS",
    "AssembledModel",
    "BuildResult",
    "ComponentSpec",
    "MeshAnalysis",
    "ParityReport",
    "assemble_urdf",
    "build_and_sync_profile",
    "compile_mjcf_from_urdf",
    "convert_cad_to_stl",
    "get_component",
    "list_components",
    "verify_urdf_mjcf_parity",
]
