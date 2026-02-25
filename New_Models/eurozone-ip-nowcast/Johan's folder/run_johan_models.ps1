param(
  [switch]$Best,
  [switch]$EA6,
  [switch]$E3,
  [switch]$Latent,
  [switch]$EzQar,
  [switch]$All
)

if (-not ($Best -or $EA6 -or $E3 -or $Latent -or $EzQar -or $All)) { $All = $true }

if ($All -or $Best) {
  python scripts/build_best_weekly_mixedfreq_nowcast.py
}
if ($All -or $EA6) {
  python scripts/build_best_weekly_mixedfreq_nowcast_ea6.py
}
if ($All -or $E3) {
  python scripts/build_grs_nowcast.py --config src/wei_config_e3_ip_nowcast.yaml
}
if ($All -or $Latent) {
  python scripts/build_latent_nowcast.py --config src/wei_config.yaml --method kalman
  python scripts/build_latent_qar_trend.py --config src/wei_config.yaml
  python scripts/build_latent_retrospective_train.py --config src/wei_config.yaml
}
if ($All -or $EzQar) {
  python scripts/build_grs_nowcast.py --config src/wei_config_ez_qar.yaml
}
