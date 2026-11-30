-- 1. Izin penuh untuk service_role (skrip Python seeding & cron GitHub Actions)
GRANT USAGE ON SCHEMA public TO service_role;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO service_role;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO service_role;

-- 2. Izin baca saja untuk anon & authenticated (frontend React di Fase 4)
GRANT USAGE ON SCHEMA public TO anon, authenticated;
GRANT SELECT ON
    public.provinces,
    public.monitoring_zones,
    public.daily_predictions,
    public.active_hotspots,
    public.active_hotspot_areas,
    public.model_evaluations
TO anon, authenticated;
