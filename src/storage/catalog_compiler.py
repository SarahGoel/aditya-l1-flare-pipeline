"""
Module: src.storage.catalog_compiler
Author: Expert Space Weather Physicist / Senior MLOps Engineer
Description: Implements Neupert Effect coincidence matching between SoLEXS 
             and HEL1OS signals, and compiles valid events into the master 
             SQLite catalog.
"""

import sqlite3
import logging
import uuid
from typing import Dict, List, Any, Optional

logger = logging.getLogger("aditya_l1_pipeline")

class CatalogCompiler:
    """
    Matches asynchronous instrument peaks based on the Neupert Effect 
    and maintains the persistent Solar Flare Catalog.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.db_path = config.get("storage", {}).get("db_path", "data/catalog/solar_flares_master.db")
        self.match_window = config.get("storage", {}).get("neupert_window_minutes", 5)
        
        self._initialize_database()

    def _initialize_database(self):
        """Creates the master SQLite schema if it does not exist."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS solar_flares (
                    flare_id TEXT PRIMARY KEY,
                    start_time TIMESTAMP,
                    peak_time TIMESTAMP,
                    end_time TIMESTAMP,
                    solexs_max_flux REAL,
                    helios_max_flux REAL,
                    flare_class TEXT,
                    quality_flags TEXT
                )
            """)
            conn.commit()
        logger.info(f"Database initialized at {self.db_path}")

    def _determine_flare_class(self, solexs_flux: float) -> str:
        """
        Maps Peak Intensity to standard GOES Flare Classes.
        (B: 1e-7, C: 1e-6, M: 1e-5, X: 1e-4 W/m^2 approx scale)
        """
        # Note: Scaling depends on your instrument calibration units
        if solexs_flux > 1000: return "X"
        if solexs_flux > 100: return "M"
        if solexs_flux > 10: return "C"
        return "B"

    def match_events(self, candidates: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Applies Neupert Effect logic: 
        Matches HEL1OS (impulsive) peaks within the SXR rise-window [Start, Peak].
        """
        solexs_events = candidates.get("solexs_candidates", [])
        helios_events = candidates.get("helios_candidates", [])
        
        compiled_events = []
        used_helios_indices = set()
        
        for s_event in solexs_events:
            match = None
            # Look for HXR peak within the SXR rise time
            for i, h_event in enumerate(helios_events):
                if i in used_helios_indices: continue
                
                # Coincidence condition: HXR spike happens before SXR peak
                if (h_event['peak_time'] >= s_event['start_time']) and \
                   (h_event['peak_time'] <= s_event['peak_time']):
                    match = h_event
                    used_helios_indices.add(i)
                    break
            
            # Construct consolidated dictionary
            event_id = str(uuid.uuid4())[:8]
            record = {
                "flare_id": event_id,
                "start_time": s_event['start_time'],
                "peak_time": s_event['peak_time'],
                "end_time": s_event['end_time'],
                "solexs_max": s_event['peak_intensity'],
                "helios_max": match['peak_intensity'] if match else 0.0,
                "flare_class": self._determine_flare_class(s_event['peak_intensity']),
                "quality_flag": "NEUPERT_MATCHED" if match else "SXR_ONLY"
            }
            compiled_events.append(record)
            
        return compiled_events

    def commit_to_catalog(self, events: List[Dict[str, Any]]):
        """Commits matched events to SQLite master."""
        if not events:
            return

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            for e in events:
                try:
                    cursor.execute("""
                        INSERT INTO solar_flares VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        e['flare_id'], e['start_time'], e['peak_time'], 
                        e['end_time'], e['solexs_max'], e['helios_max'], 
                        e['flare_class'], e['quality_flag']
                    ))
                except sqlite3.IntegrityError:
                    logger.warning(f"Flare ID {e['flare_id']} already exists. Skipping.")
            conn.commit()
        logger.info(f"Successfully committed {len(events)} events to database.")