import os
import json
import ee
import time
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from google.oauth2 import service_account

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def init_gee():
    """Initializes Earth Engine with explicit status logging."""
    gee_json_str = os.getenv("GEE_JSON")
    if not gee_json_str:
        print("❌ [AUTH] GEE_JSON not found in environment variables.")
        raise HTTPException(status_code=500, detail="GEE_JSON environment variable not set.")
    
    try:
        gee_json = json.loads(gee_json_str)
        if 'private_key' in gee_json:
            gee_json['private_key'] = gee_json['private_key'].replace('\\n', '\n')
            
        credentials = service_account.Credentials.from_service_account_info(
            gee_json, 
            scopes=['https://www.googleapis.com/auth/earthengine']
        )
        project_id = gee_json.get('project_id', 'iedcurban')
        
        # Initialize
        ee.Initialize(credentials=credentials, project=project_id)
        print(f"✅ [GEE] Authenticated successfully with project: {project_id}")
    except Exception as e:
        print(f"❌ [AUTH] Initialization failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"GEE Initialization failed: {str(e)}")

@app.get("/api/data")
def get_spectron_data(
    lat: float = Query(22.5726), 
    lon: float = Query(88.3639), 
    year: int = Query(None)
):
    start_time = time.time()
    print(f"\n🚀 [QUERY] New request received: Lat={lat}, Lon={lon}, Year={year or 'ALL (2010-2025)'}")
    
    # 1. Initialize Connection
    init_gee()
    
    try:
        # 2. Setup Geometry
        poi = ee.Geometry.Point([lon, lat]).buffer(3000)
        years_list = ee.List([year]) if year else ee.List.sequence(2010, 2025)
        months_list = ee.List.sequence(1, 12)
        
        print(f"📡 [SERVER] Requesting data from Google Earth Engine for {years_list.length().getInfo()} year(s)...")

        # --- GEE LOGIC ---
        def calculate_sprawl(y):
            y = ee.Number(y)
            is_recent = y.gte(2016)
            ghsl = ee.ImageCollection("JRC/GHSL/P2023A/GHS_BUILT_S") \
                .filterDate(ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y, 12, 31)).first()
            dw_max = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1") \
                .filterBounds(poi) \
                .filterDate('2016-01-01', ee.Date.fromYMD(y, 12, 31)) \
                .select('built').max().clip(poi)

            stats = ee.Dictionary(ee.Algorithms.If(
                is_recent,
                dw_max.reduceRegion(reducer=ee.Reducer.mean(), geometry=poi, scale=30),
                ee.Image(ee.Algorithms.If(ghsl, ghsl, ee.ImageCollection("JRC/GHSL/P2023A/GHS_BUILT_S").sort('system:time_start', False).first())) \
                    .select('built_surface').reduceRegion(reducer=ee.Reducer.mean(), geometry=poi, scale=100)
            ))
            val = ee.Algorithms.If(is_recent, ee.Number(stats.values().get(0)).multiply(100), stats.values().get(0))
            return ee.Feature(None, {'year': y, 'label': 'Urban Footprint %', 'value': val})

        def calculate_monthly(y):
            def inner_month(m):
                start = ee.Date.fromYMD(y, m, 1)
                end = start.advance(1, 'month')
                rain_coll = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterBounds(poi).filterDate(start, end)
                rain_val = ee.Algorithms.If(rain_coll.size().gt(0), rain_coll.sum().reduceRegion(ee.Reducer.mean(), poi, 5000).get('precipitation'), 0)
                no2_coll = ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_NO2").filterBounds(poi).filterDate(start, end)
                aqi_val = ee.Algorithms.If(no2_coll.size().gt(0), no2_coll.mean().reduceRegion(ee.Reducer.mean(), poi, 1113).get('tropospheric_NO2_column_number_density'), None)
                lst_coll = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(poi).filterDate(start, end)
                max_temp = ee.Algorithms.If(lst_coll.size().gt(0), ee.Image(lst_coll.qualityMosaic('ST_B10')).select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).reduceRegion(ee.Reducer.max(), poi, 30).get('ST_B10'), None)
                viirs_coll = ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG").filterBounds(poi).filterDate(start, end).select('avg_rad')
                nightlife = ee.Algorithms.If(viirs_coll.size().gt(0), ee.Number(viirs_coll.mean().reduceRegion(ee.Reducer.max(), poi, 500).get('avg_rad')).subtract(ee.Number(viirs_coll.mean().reduceRegion(ee.Reducer.mean(), poi, 500).get('avg_rad'))), 0)
                return ee.Feature(None, {'year': y, 'month': m, 'rain_mm': rain_val, 'aqi_no2': aqi_val, 'max_temp_c': max_temp, 'nightlife_vibe': nightlife})
            return months_list.map(inner_month)

        sprawl_series = years_list.map(calculate_sprawl)
        monthly_series = years_list.map(calculate_monthly).flatten()

        # 3. Pull Data from GEE
        print("⌛ [GEE] Processing complex aggregation (this may take a moment)...")
        result = ee.Dictionary({
            'property_metadata': {'lat': lat, 'lon': lon, 'radius': '3km'},
            'yearly_urban_growth': sprawl_series,
            'monthly_environmental_timeline': monthly_series
        }).getInfo()

        duration = round(time.time() - start_time, 2)
        print(f"✨ [DONE] Query completed in {duration} seconds.")
        return result

    except Exception as e:
        print(f"💥 [ERROR] GEE Compute failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"GEE Compute Error: {str(e)}")

@app.get("/api/health")
def health():
    print("💓 [HEALTH] Heartbeat check received.")
    return {"status": "online", "project": "iedcurban"}