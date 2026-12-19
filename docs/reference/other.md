# Other modules

## Units

::: ensim.utils.units
    options:
      members:
        - Quantity
        - UnitSystem
        - to_si
        - from_si
        - convert
        - display_unit

## Drag

::: ensim.core.drag
    options:
      members:
        - DragBuildup
        - drag_curve
        - nose_pressure_cd
        - skin_friction_coefficient

## Wind

::: ensim.core.wind
    options:
      members:
        - WindProfile

## Projects

::: ensim.core.project_manager
    options:
      members:
        - ProjectManager
        - ProjectData
        - ProjectFileError

## Equilibrium

::: ensim.core.chemistry
    options:
      members:
        - CombustionProblem

## Cooling

::: ensim.core.cooling
    options:
      members:
        - analyze_cooling_system
        - CoolingSystemDesign
        - CoolingChannel
        - bartz_heat_transfer_coefficient
        - coolant_heat_transfer_coefficient

## Acoustics

::: ensim.core.instability
    options:
      members:
        - analyze_combustion_instability
        - InstabilityResult
        - AcousticMode
        - calculate_chugging_frequency

## Engine uncertainty

::: ensim.core.engine_uq
    options:
      members:
        - propagate_engine_uncertainty
        - EngineUncertainty
        - EngineUQResult
        - EngineUQInput
        - EngineUQAnalyzer
