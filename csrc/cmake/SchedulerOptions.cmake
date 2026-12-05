# Team 36 scheduler experiments for local header consumers and test drivers.
function(flashmoe_scheduler_options target visibility)
  foreach(feature SKIP_TAIL EMPTY_VOTE GUARDED_POLL)
    option(FLASHMOE_SCHED_${feature} "Enable scheduler ${feature}" OFF)
    if(FLASHMOE_SCHED_${feature})
      target_compile_definitions(${target} ${visibility} FLASHMOE_SCHED_${feature}=1)
    endif()
  endforeach()
endfunction()
