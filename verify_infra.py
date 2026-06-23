from src.utils.config_loader import PipelineConfig
from src.utils.system_logger import setup_logger

if __name__ == "__main__":
    # 1. Initialize Logger
    logger = setup_logger()
    logger.info("Initializing system context verification framework.")

    # 2. Access Core Config Engine
    try:
        config = PipelineConfig("config/pipeline_config.yaml")
        logger.info(f"Configuration compiled successfully. Context: {config}")
        
        # Read sub-element values
        target_rate = config["cadence"]["target_cadence"]
        logger.info(f"Target system alignment window size: {target_rate}")
        
        # Verify Immutability Guardrail
        # The line below will trigger a TypeError, proving our data properties are locked down.
        config["cadence"]["target_cadence"] = "1s"
        
    except TypeError as mutability_error:
        logger.warning(f"Immutability guardrail successfully blocked parameter modification: {mutability_error}")
    except Exception as general_error:
        logger.error(f"Pipeline environment check failed: {general_error}", exc_info=True)
    