import numpy as np
from astropy.io import fits
from pathlib import Path

def create_mock_telemetry():
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    fits_path = raw_dir / "solexs_mock_l1.fits"
    
    # Generate 200 continuous seconds of observation steps
    time_steps = np.arange(0, 200, 1.0)
    
    # Inject an artificial orbital gap of 400 seconds halfway through 
    time_steps[100:] += 400.0
    
    # Baseline sensor rate
    rate = np.random.normal(loc=150.0, scale=5.0, size=len(time_steps))
    
    # Inject an absolute unphysical cosmic ray burst (huge anomaly) at index 50
    rate[50] = 5000.0
    
    energy_channel = np.random.choice([1, 2, 3], size=len(time_steps))
    
    # Package data into astropy FITS Binary Table structure
    col1 = fits.Column(name='TIME', format='D', array=time_steps)
    col2 = fits.Column(name='rate', format='E', array=rate)
    col3 = fits.Column(name='energy_channel', format='J', array=energy_channel)
    
    hdu_table = fits.BinTableHDU.from_columns([col1, col2, col3], name='SCIENCE')
    
    # Inject primary mock header references
    primary_hdu = fits.PrimaryHDU()
    hdul = fits.HDUList([primary_hdu, hdu_table])
    hdul.writeto(fits_path, overwrite=True)
    print(f"[SUCCESS] Synthetic FITS telemetry generated at: {fits_path}")

if __name__ == "__main__":
    create_mock_telemetry()