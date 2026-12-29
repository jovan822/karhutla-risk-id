"""
Utilitas operasional live (Fase 3):
- Agregasi titik panas FIRMS ke tanggal lokal zona untuk verifikasi harian
- Perhitungan metrik validasi live berjalan (Precision, Recall, F1, PR-AUC, Brier)
- Penyusunan & pengiriman notifikasi peringatan dini opsional (Discord / Telegram)
"""

from collections import Counter
from datetime import datetime, timezone

RISK_LEVEL_RANK = {
    "Rendah": 0,
    "Sedang": 1,
    "Tinggi": 2,
    "Ekstrem": 3,
}


def extract_local_hotspot_counts(
    hotspot_rows: list[dict], zone_tz_map: dict, default_tz=timezone.utc
) -> dict[tuple[str, str], int]:
    """Menghitung jumlah titik panas per (zone_id, tanggal_lokal_YYYY-MM-DD) dari baris FIRMS."""
    counts: Counter[tuple[str, str]] = Counter()
    for row in hotspot_rows or []:
        zid = row.get("zone_id")
        if not zid:
            continue
        raw_dt = str(row.get("acq_datetime") or "").strip()
        try:
            dt_utc = datetime.strptime(raw_dt, "%Y-%m-%d %H%M UTC").replace(tzinfo=timezone.utc)
            tz = zone_tz_map.get(zid, default_tz)
            local_date = dt_utc.astimezone(tz).date().isoformat()
        except ValueError:
            if len(raw_dt) >= 10:
                local_date = raw_dt[:10]
            else:
                continue
        counts[(str(zid), local_date)] += 1
    return dict(counts)


def _average_precision(y_true: list[int], y_prob: list[float]) -> float | None:
    """Menghitung exact step-function PR-AUC (setara sklearn.metrics.average_precision_score)."""
    total_pos = sum(y_true)
    if total_pos == 0:
        return None

    # Kelompokkan skor identik agar penanganan tie persis sama dengan scikit-learn
    by_score: dict[float, list[int]] = {}
    for yt, yp in zip(y_true, y_prob):
        by_score.setdefault(yp, [0, 0])
        if yt:
            by_score[yp][0] += 1
        else:
            by_score[yp][1] += 1

    ap = 0.0
    tp = 0
    fp = 0
    prev_recall = 0.0
    for score in sorted(by_score.keys(), reverse=True):
        pos_cnt, neg_cnt = by_score[score]
        tp += pos_cnt
        fp += neg_cnt
        recall = tp / total_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap


def compute_live_verification_metrics(
    verified_rows: list[dict], window_days: int = 30
) -> dict | None:
    """
    Menghitung metrik verifikasi live dari baris prediction_archive yang sudah memiliki
    observed_fire (True/False). Mengembalikan None bila belum ada sampel terverifikasi.
    """
    rows = [
        r for r in (verified_rows or [])
        if r.get("observed_fire") is not None and r.get("prob_calibrated") is not None
    ]
    if not rows:
        return None

    y_true: list[int] = []
    y_prob: list[float] = []
    tp = fp = tn = fn = 0
    brier_sum = 0.0
    dates: list[str] = []

    for r in rows:
        actual = 1 if bool(r["observed_fire"]) else 0
        prob = min(1.0, max(0.0, float(r["prob_calibrated"])))
        thresh = float(r.get("decision_threshold") or 0.19)
        pred = 1 if prob >= thresh else 0

        y_true.append(actual)
        y_prob.append(prob)
        brier_sum += (prob - actual) ** 2
        if r.get("forecast_date"):
            dates.append(str(r["forecast_date"])[:10])

        if actual == 1 and pred == 1:
            tp += 1
        elif actual == 0 and pred == 1:
            fp += 1
        elif actual == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    n = len(rows)
    pos = tp + fn
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else (0.0 if pos > 0 else None)
    recall = round(tp / pos, 4) if pos > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = round(2.0 * precision * recall / (precision + recall), 4)
    elif pos > 0:
        f1 = 0.0
    else:
        f1 = None

    ap = _average_precision(y_true, y_prob)
    return {
        "window_days": int(window_days),
        "date_start": min(dates) if dates else None,
        "date_end": max(dates) if dates else None,
        "total_samples": n,
        "positive_samples": pos,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "pr_auc": round(ap, 4) if ap is not None else None,
        "brier_score": round(brier_sum / n, 4),
    }


def build_alert_digest(
    h0_predictions: list[dict],
    prev_h0_by_zone: dict[str, dict],
    zones_by_id: dict[str, dict],
    now_wib: datetime,
    dashboard_url: str = "https://hotspotriskid.vercel.app",
    max_items: int = 10,
) -> str | None:
    """
    Menyusun ringkasan peringatan dini jika ada zona berstatus Ekstrem atau melonjak >= 2 tingkat
    dibanding prediksi H+0 sebelumnya. Mengembalikan None jika tidak ada zona yang memicu alert.
    """
    triggered = []
    for pred in h0_predictions or []:
        if int(pred.get("horizon", 0)) != 0:
            continue
        zid = pred.get("zone_id")
        cat = str(pred.get("risk_category") or "")
        cur_rank = RISK_LEVEL_RANK.get(cat, -1)
        prev = (prev_h0_by_zone or {}).get(zid)
        prev_cat = str(prev.get("risk_category") or "") if prev else ""
        prev_rank = RISK_LEVEL_RANK.get(prev_cat, -1)
        jump = (cur_rank - prev_rank) if (cur_rank >= 0 and prev_rank >= 0) else 0

        is_extreme = cat == "Ekstrem"
        is_big_jump = jump >= 2
        if not (is_extreme or is_big_jump):
            continue

        z = (zones_by_id or {}).get(zid, {})
        reason = f"Ekstrem (naik {prev_cat}->{cat})" if (is_extreme and is_big_jump) else (
            "Ekstrem" if is_extreme else f"Lonjakan {prev_cat}->{cat}"
        )
        triggered.append({
            "zone_id": zid,
            "province_id": str(z.get("province_id") or "").zfill(2) if z.get("province_id") else "",
            "kecamatan": z.get("kecamatan_name") or zid,
            "kabupaten": z.get("kabupaten_name") or "",
            "province": z.get("province_name") or "",
            "prob": float(pred.get("prob_calibrated") or 0.0),
            "reason": reason,
        })

    if not triggered:
        return None

    triggered.sort(key=lambda x: x["prob"], reverse=True)
    base_url = (dashboard_url or "https://hotspotriskid.vercel.app").rstrip("/")
    lines = [
        f"[HotspotRiskID] Peringatan Dini Karhutla — {now_wib.strftime('%d %b %Y %H:%M WIB')}",
        f"Terdeteksi {len(triggered)} zona berstatus Ekstrem atau melonjak >=2 tingkat:",
    ]
    for item in triggered[:max_items]:
        loc_parts = [p for p in (f"Kec. {item['kecamatan']}", item["kabupaten"], item["province"]) if p]
        link = f"{base_url}/?prov={item['province_id']}&zone={item['zone_id']}&h=0" if item["province_id"] else base_url
        lines.append(
            f"- {', '.join(loc_parts)}: {item['prob'] * 100:.1f}% [{item['reason']}] ({link})"
        )

    if len(triggered) > max_items:
        lines.append(f"... dan {len(triggered) - max_items} zona lainnya di {base_url}")

    return "\n".join(lines)


def send_webhook_alert(
    message: str,
    webhook_url: str = "",
    telegram_bot_token: str = "",
    telegram_chat_id: str = "",
    http_post=None,
) -> list[str]:
    """
    Mengirim notifikasi ke Discord/generic webhook dan/atau Telegram Bot API bila secret tersedia.
    Mengembalikan daftar kanal yang berhasil dikirimi pesan.
    """
    if not message:
        return []

    if http_post is None:
        import requests

        http_post = requests.post

    sent_channels: list[str] = []
    webhook_url = (webhook_url or "").strip()
    telegram_bot_token = (telegram_bot_token or "").strip()
    telegram_chat_id = (telegram_chat_id or "").strip()

    if webhook_url:
        # Discord menerima `content` (maks 2000 char); payload kompatibel untuk webhook generik
        payload = {"content": message[:1950]}
        resp = http_post(webhook_url, json=payload, timeout=10)
        resp.raise_for_status()
        sent_channels.append("webhook")

    if telegram_bot_token and telegram_chat_id:
        tg_url = f"https://api.telegram.org/bot{telegram_bot_token}/sendMessage"
        resp = http_post(
            tg_url,
            json={
                "chat_id": telegram_chat_id,
                "text": message[:4000],
                "disable_web_page_preview": True,
            },
            timeout=10,
        )
        resp.raise_for_status()
        sent_channels.append("telegram")

    return sent_channels
