#!/usr/bin/env python3
import sys
import os
import time
import json
import re
from typing import Dict, List, Any, Optional
from datetime import datetime

import numpy as np
import pandas as pd
from fuzzywuzzy import fuzz


class EnhancedCache:
    def __init__(self):
        self.fuzzy_cache: Dict[Any, float] = {}
        self.text_clean_cache: Dict[str, str] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def get_fuzzy_similarity(self, text1: Any, text2: Any) -> float:
        key = tuple(sorted([str(text1).strip().lower(), str(text2).strip().lower()]))
        if key in self.fuzzy_cache:
            self.cache_hits += 1
            return self.fuzzy_cache[key]
        self.cache_misses += 1
        if not text1 or not text2 or pd.isna(text1) or pd.isna(text2):
            similarity = 0.0
        else:
            ratio = fuzz.ratio(text1, text2)
            partial_ratio = fuzz.partial_ratio(text1, text2)
            token_sort_ratio = fuzz.token_sort_ratio(text1, text2)
            token_set_ratio = fuzz.token_set_ratio(text1, text2)
            similarity = float(max(ratio, partial_ratio, token_sort_ratio, token_set_ratio))
        self.fuzzy_cache[key] = similarity
        return similarity

    def get_clean_text(self, text: Optional[Any]) -> str:
        if text in self.text_clean_cache:
            self.cache_hits += 1
            return self.text_clean_cache[text]  # type: ignore[index]
        self.cache_misses += 1
        if pd.isna(text) or text is None:
            cleaned = ""
        else:
            text_str = str(text).strip()
            cleaned = re.sub(r"\s+", " ", text_str)
            cleaned = re.sub(r"[^\w\s\u0600-\u06FF]", "", cleaned)
        self.text_clean_cache[text] = cleaned  # type: ignore[index]
        return cleaned

    def get_stats(self) -> Dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate_percent": (self.cache_hits / total * 100) if total else 0.0,
            "fuzzy_cache_size": len(self.fuzzy_cache),
            "text_clean_cache_size": len(self.text_clean_cache),
        }


enhanced_cache = EnhancedCache()


def enhanced_vectorized_distance(lat1_array, lon1_array, lat2_array, lon2_array, algorithm: str = "haversine"):
    try:
        lat1 = np.array(lat1_array, dtype=np.float64)
        lon1 = np.array(lon1_array, dtype=np.float64)
        lat2 = np.array(lat2_array, dtype=np.float64)
        lon2 = np.array(lon2_array, dtype=np.float64)
    except (ValueError, TypeError):
        return np.full(len(lat1_array), np.inf)

    valid = (
        ~np.isnan(lat1) & ~np.isnan(lon1) & ~np.isnan(lat2) & ~np.isnan(lon2) &
        (lat1 >= -90) & (lat1 <= 90) & (lat2 >= -90) & (lat2 <= 90) &
        (lon1 >= -180) & (lon1 <= 180) & (lon2 >= -180) & (lon2 <= 180) &
        ~np.isinf(lat1) & ~np.isinf(lon1) & ~np.isinf(lat2) & ~np.isinf(lon2)
    )

    distances = np.full(len(lat1), np.inf, dtype=np.float64)
    if not np.any(valid):
        return distances

    vlat1, vlon1, vlat2, vlon2 = lat1[valid], lon1[valid], lat2[valid], lon2[valid]

    if algorithm == "haversine":
        lat1_rad = np.radians(vlat1)
        lon1_rad = np.radians(vlon1)
        lat2_rad = np.radians(vlat2)
        lon2_rad = np.radians(vlon2)
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        earth_radius = 6378137.0
        vdist = earth_radius * c
    elif algorithm == "euclidean":
        lat_diff = vlat2 - vlat1
        lon_diff = vlon2 - vlon1
        lat_meters = lat_diff * 111320
        lon_meters = lon_diff * 111320 * np.cos(np.radians((vlat1 + vlat2) / 2))
        vdist = np.sqrt(lat_meters**2 + lon_meters**2)
    else:
        raise ValueError("Unknown distance algorithm")

    distances[valid] = vdist
    return distances


class EnhancedColumnMapper:
    def __init__(self):
        self.main_patterns = {
            'Entity ID': ['entity_id', 'entityid', 'entity id', 'id', 'رقم المعرف entityid', 'معرف الكيان', 'رقم الكيان'],
            'Global ID': ['global_id', 'globalid', 'global id', 'guid', 'رقم المعرف globalid', 'المعرف العالمي', 'الرقم العالمي'],
            'اسم المنشأة باللغة العربية': ['اسم المنشأة باللغة العربية', 'الاسم العربي', 'اسم المنشأة', 'arabic_name', 'facility_name_arabic', 'name_arabic'],
            'اسم المنشأة باللغة الإنجليزية': ['اسم المنشأة باللغة الإنجليزية', 'الاسم الإنجليزي', 'english_name', 'facility_name_english', 'name_english'],
            'خط العرض': ['خط العرض', 'latitude', 'lat', 'y_coord', 'y', 'الإحداثي الشمالي'],
            'خط الطول': ['خط الطول', 'longitude', 'lng', 'lon', 'x_coord', 'x', 'الإحداثي الشرقي'],
            'رخصة السياحة': ['رخصة السياحة', 'tourism_license', 'tourist_license', 'الرخصة السياحية'],
            'رخصة بلدي': ['رخصة بلدي', 'municipal_license', 'balady_license', 'الرخصة البلدية'],
            'Visit_Label': ['visit_label', 'visitlabel'],
            'حالة التقرير': ['حالة التقرير', 'report_status', 'status'],
            'عدد الغرف': ['عدد الغرف', 'rooms', 'room_count'],
            'عدد الأدوار': ['عدد الأدوار', 'floors', 'floor_count'],
            'عدد الأسرة': ['عدد الأسرة', 'beds', 'bed_count'],
            'حالة المنشأة': ['حالة المنشأة', 'facility_status'],
            'نوع نشاط المنشاة': ['نوع نشاط المنشاة', 'accommodation_type'],
            'هل المنشأة تقدم خدمات المبيت اليومي؟': ['هل المنشأة تقدم خدمات المبيت اليومي؟', 'accommodation_service']
        }
        self.snapshot_patterns = {
            'ENTITY_ID': ['entity_id', 'entityid', 'id'],
            'arabic_sentences': ['arabic_sentences', 'arabic_name', 'name_arabic'],
            'english_sentences': ['english_sentences', 'english_name', 'name_english'],
            'LAT_INSPECTION': ['lat_inspection', 'latitude', 'lat', 'y'],
            'LNG_INSPECTION': ['lng_inspection', 'longitude', 'lng', 'lon', 'x'],
        }
        self.gr_patterns = {
            'entity_id': ['entity_id', 'entityid', 'id'],
            'arabic_sentences': ['arabic_sentences', 'arabic_name', 'name_arabic'],
            'english_sentences': ['english_sentences', 'english_name', 'name_english'],
            'x': ['x', 'longitude', 'lng', 'lon'],
            'y': ['y', 'latitude', 'lat'],
        }

    def auto_detect_columns(self, df: pd.DataFrame, patterns: Dict[str, List[str]]) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        available = [col.lower().strip() for col in df.columns]
        for target, names in patterns.items():
            for name in names:
                if name.lower() in available:
                    original = df.columns[available.index(name.lower())]
                    mapping[original] = target
                    break
                for col in df.columns:
                    if name.lower() in col.lower():
                        mapping[col] = target
                        break
                if target in mapping.values():
                    break
        return mapping

    def map_columns(self, df: pd.DataFrame, file_type: str) -> pd.DataFrame:
        patterns = self.main_patterns if file_type == 'main' else self.snapshot_patterns if file_type == 'snapshot' else self.gr_patterns if file_type in ('golden', 'gr') else {}
        mapping = self.auto_detect_columns(df, patterns) if patterns else {}
        return df.rename(columns=mapping) if mapping else df.copy()


class EnhancedDuplicateDetector:
    def __init__(self, distance_threshold: float = 300.0):
        self.distance_threshold = distance_threshold
        self.snapshot_spatial_index: Optional[Dict[str, Any]] = None
        self.gr_spatial_index: Optional[Dict[str, Any]] = None

    def preprocess_snapshot_data(self, snapshot_df: pd.DataFrame):
        if snapshot_df.empty:
            return
        valid = (
            snapshot_df.get('LAT_INSPECTION').notna() &
            snapshot_df.get('LNG_INSPECTION').notna() &
            (snapshot_df.get('LAT_INSPECTION') != 0) &
            (snapshot_df.get('LNG_INSPECTION') != 0)
        )
        if valid.any():
            vs = snapshot_df.loc[valid].copy()
            self.snapshot_spatial_index = {
                'lats': vs['LAT_INSPECTION'].values,
                'lons': vs['LNG_INSPECTION'].values,
                'indices': vs.index.values,
                'data': vs,
                'entity_ids': vs['ENTITY_ID'].astype(str).values,
            }

    def preprocess_gr_data(self, gr_df: pd.DataFrame):
        if gr_df.empty:
            return
        valid = (
            gr_df.get('x').notna() & gr_df.get('y').notna() &
            (gr_df.get('x') != 0) & (gr_df.get('y') != 0)
        )
        if valid.any():
            vg = gr_df.loc[valid].copy()
            self.gr_spatial_index = {
                'lats': vg['y'].values,
                'lons': vg['x'].values,
                'indices': vg.index.values,
                'data': vg,
                'entity_ids': vg['entity_id'].astype(str).values,
            }

    def find_nearby_records(self, main_lat: float, main_lon: float, spatial_index: dict) -> List[Dict[str, Any]]:
        if not spatial_index or pd.isna(main_lat) or pd.isna(main_lon):
            return []
        distances = enhanced_vectorized_distance([main_lat]*len(spatial_index['lats']), [main_lon]*len(spatial_index['lons']), spatial_index['lats'], spatial_index['lons'])
        mask = distances <= self.distance_threshold
        indices = spatial_index['indices'][mask]
        dists = distances[mask]
        ids = spatial_index['entity_ids'][mask]
        records: List[Dict[str, Any]] = []
        for i, idx in enumerate(indices):
            records.append({
                'index': int(idx),
                'entity_id': str(ids[i]),
                'distance': float(dists[i]),
                'data': spatial_index['data'].loc[idx],
            })
        records.sort(key=lambda x: x['distance'])
        return records


class EnhancedConsistencyChecker:
    def __init__(self, distance_threshold: float = 300.0, name_threshold: float = 70.0):
        self.distance_threshold = distance_threshold
        self.name_threshold = name_threshold
        self.detector = EnhancedDuplicateDetector(distance_threshold)

    def check_consistency(self, main_row: pd.Series, snapshot_df: pd.DataFrame, gr_df: pd.DataFrame) -> Dict[str, Any]:
        out = {"consistency_warnings": [], "snapshot_analysis": {}, "gr_analysis": {}, "overall_consistency_score": 100.0}
        main_lat = main_row.get('خط العرض')
        main_lon = main_row.get('خط الطول')
        ar_name = main_row.get('اسم المنشأة باللغة العربية', '')
        en_name = main_row.get('اسم المنشأة باللغة الإنجليزية', '')
        score = 100.0
        if self.detector.snapshot_spatial_index and pd.notna(main_lat) and pd.notna(main_lon):
            nearby = self.detector.find_nearby_records(main_lat, main_lon, self.detector.snapshot_spatial_index)
            issues = []
            for rec in nearby[:5]:
                snap = rec['data']
                ar = enhanced_cache.get_fuzzy_similarity(ar_name, snap.get('arabic_sentences', ''))
                en = enhanced_cache.get_fuzzy_similarity(en_name, snap.get('english_sentences', ''))
                mx = max(ar, en)
                if mx < self.name_threshold:
                    issues.append({"entity_id": rec['entity_id'], "distance": rec['distance'], "arabic_similarity": ar, "english_similarity": en, "max_similarity": mx, "issue_type": "name_inconsistency"})
                    out['consistency_warnings'].append(f"Snapshot entity {rec['entity_id']} {rec['distance']:.0f}m: AR {ar:.1f}% EN {en:.1f}%")
                    score -= min(20, (self.name_threshold - mx) / 2)
            out['snapshot_analysis'] = {"nearby_records_checked": len(nearby), "consistency_issues": len(issues), "issues": issues}
        if self.detector.gr_spatial_index and pd.notna(main_lat) and pd.notna(main_lon):
            nearby = self.detector.find_nearby_records(main_lat, main_lon, self.detector.gr_spatial_index)
            issues = []
            for rec in nearby[:5]:
                gr = rec['data']
                ar = enhanced_cache.get_fuzzy_similarity(ar_name, gr.get('arabic_sentences', ''))
                en = enhanced_cache.get_fuzzy_similarity(en_name, gr.get('english_sentences', ''))
                mx = max(ar, en)
                if mx < self.name_threshold:
                    issues.append({"entity_id": rec['entity_id'], "distance": rec['distance'], "arabic_similarity": ar, "english_similarity": en, "max_similarity": mx, "issue_type": "name_inconsistency"})
                    out['consistency_warnings'].append(f"GR entity {rec['entity_id']} {rec['distance']:.0f}m: AR {ar:.1f}% EN {en:.1f}%")
                    score -= min(20, (self.name_threshold - mx) / 2)
            out['gr_analysis'] = {"nearby_records_checked": len(nearby), "consistency_issues": len(issues), "issues": issues}
        out['overall_consistency_score'] = max(0.0, score)
        return out


class EnhancedBusinessRuleClassifier:
    def _validate_facility_status(self, row: pd.Series) -> Dict[str, Any]:
        res = {"passed": True, "issues": [], "warnings": [], "details": []}
        status = row.get('حالة المنشأة')
        acc_type = row.get('نوع نشاط المنشاة')
        provides = row.get('هل المنشأة تقدم خدمات المبيت اليومي؟')
        if (pd.notna(status) and 'تعمل' in str(status) and pd.notna(provides) and str(provides).strip() == 'نعم'):
            if pd.isna(acc_type) or not str(acc_type).strip():
                res['passed'] = False
                res['issues'].append('Working accommodation facility missing accommodation type')
                res['details'].append('BR-001 failed')
        if (pd.notna(status) and 'لا تعمل' in str(status) and pd.notna(provides) and str(provides).strip() == 'نعم'):
            res['warnings'].append('Non-working facility claims accommodation services')
            res['details'].append('BR-002 warning')
        return res

    def _validate_accommodation_type(self, row: pd.Series) -> Dict[str, Any]:
        res = {"passed": True, "issues": [], "warnings": [], "details": []}
        acc_type = row.get('نوع نشاط المنشاة')
        provides = row.get('هل المنشأة تقدم خدمات المبيت اليومي؟')
        rooms = row.get('عدد الغرف')
        if (pd.notna(acc_type) and str(acc_type).strip() and pd.notna(provides) and str(provides).strip() == 'لا'):
            res['warnings'].append('Accommodation type but services=No')
            res['details'].append('BR-003 warning')
        if (pd.notna(provides) and str(provides).strip() == 'نعم' and (pd.isna(rooms) or not str(rooms).strip() or str(rooms).strip() == '0')):
            res['warnings'].append('Accommodation facility missing/zero room count')
            res['details'].append('BR-004 warning')
        return res

    def _validate_license_consistency(self, row: pd.Series) -> Dict[str, Any]:
        res = {"passed": True, "issues": [], "warnings": [], "details": []}
        tourism = row.get('رخصة السياحة')
        municipal = row.get('رخصة بلدي')
        provides = row.get('هل المنشأة تقدم خدمات المبيت اليومي؟')
        if (pd.notna(provides) and str(provides).strip() == 'نعم'):
            has_t = pd.notna(tourism) and str(tourism).strip()
            has_m = pd.notna(municipal) and str(municipal).strip()
            if not has_t and not has_m:
                res['issues'].append('Accommodation missing both licenses')
                res['details'].append('BR-005 failed')
                res['passed'] = False
        return res

    def _validate_operational_status(self, row: pd.Series) -> Dict[str, Any]:
        res = {"passed": True, "issues": [], "warnings": [], "details": []}
        facility_status = row.get('حالة المنشأة')
        report_status = row.get('حالة التقرير')
        if (pd.notna(report_status) and 'مقبولة من المشرف' in str(report_status) and (pd.isna(facility_status) or not str(facility_status).strip())):
            res['warnings'].append('Approved report missing facility status')
            res['details'].append('BR-006 warning')
        return res

    def classify_record(self, row: pd.Series) -> Dict[str, Any]:
        result = {"business_rule_status": "Passed", "business_rule_issues": [], "business_rule_warnings": [], "detailed_comments": [], "rule_analysis": {}, "compliance_score": 100.0}
        rules = {
            'facility_status_rules': self._validate_facility_status,
            'accommodation_type_rules': self._validate_accommodation_type,
            'license_consistency_rules': self._validate_license_consistency,
            'operational_status_rules': self._validate_operational_status,
        }
        score = 100.0
        total_rules = len(rules)
        for name, fn in rules.items():
            try:
                rr = fn(row)
                result['rule_analysis'][name] = rr
                if not rr['passed']:
                    result['business_rule_issues'].extend(rr['issues'])
                    score -= (100 / total_rules) * 0.8
                if rr['warnings']:
                    result['business_rule_warnings'].extend(rr['warnings'])
                    score -= len(rr['warnings']) * 5
                result['detailed_comments'].extend(rr['details'])
            except Exception as e:
                result['detailed_comments'].append(f"Error in {name}: {e}")
                score -= 10
        result['compliance_score'] = max(0.0, score)
        if result['business_rule_issues']:
            result['business_rule_status'] = 'Failed' if score < 60 else 'Manual Check'
        elif result['business_rule_warnings']:
            result['business_rule_status'] = 'Manual Check'
        else:
            result['business_rule_status'] = 'Passed'
        return result


class EnhancedCommentBasedValidator:
    def _validate_coordinates(self, row: pd.Series) -> Dict[str, Any]:
        res = {"passed": True, "issues": [], "warnings": [], "details": [], "score_deduction": 0}
        lat = row.get('خط العرض')
        lon = row.get('خط الطول')
        if pd.isna(lat) or pd.isna(lon):
            res.update({"passed": False, "issues": ['Missing coordinates'], "details": ['Coordinates missing'], "score_deduction": 25})
            return res
        try:
            lat_num = float(lat)
            lon_num = float(lon)
            if not (-90 <= lat_num <= 90):
                res.update({"passed": False, "issues": [f"Invalid latitude: {lat_num}"], "details": [f"Latitude {lat_num} out of range"], "score_deduction": 20})
            elif not (-180 <= lon_num <= 180):
                res.update({"passed": False, "issues": [f"Invalid longitude: {lon_num}"], "details": [f"Longitude {lon_num} out of range"], "score_deduction": 20})
            else:
                sa_lat = (16.0, 32.5)
                sa_lon = (34.0, 55.7)
                if not (sa_lat[0] <= lat_num <= sa_lat[1]):
                    res['warnings'].append('Latitude outside Saudi bounds')
                    res['details'].append(f"Latitude {lat_num:.4f} outside KSA")
                    res['score_deduction'] = 10
                elif not (sa_lon[0] <= lon_num <= sa_lon[1]):
                    res['warnings'].append('Longitude outside Saudi bounds')
                    res['details'].append(f"Longitude {lon_num:.4f} outside KSA")
                    res['score_deduction'] = 10
                else:
                    res['details'].append(f"Valid coordinates ({lat_num:.4f}, {lon_num:.4f})")
        except (ValueError, TypeError):
            res.update({"passed": False, "issues": ['Invalid coordinate format'], "details": ['Coordinates not numeric'], "score_deduction": 25})
        return res

    def _validate_facility_names(self, row: pd.Series) -> Dict[str, Any]:
        res = {"passed": True, "issues": [], "warnings": [], "details": [], "score_deduction": 0}
        ar = row.get('اسم المنشأة باللغة العربية')
        en = row.get('اسم المنشأة باللغة الإنجليزية')
        provides = row.get('هل المنشأة تقدم خدمات المبيت اليومي؟')
        if pd.notna(provides) and str(provides).strip() == 'نعم':
            if pd.isna(ar) or not str(ar).strip():
                res.update({"passed": False, "issues": ['Missing Arabic name'], "details": ['Arabic name required for accommodation'], "score_deduction": 30})
            else:
                ar_clean = enhanced_cache.get_clean_text(str(ar))
                if len(ar_clean) < 3:
                    res['warnings'].append('Arabic name too short')
                    res['details'].append('Arabic name appears short')
                    res['score_deduction'] = 5
                else:
                    res['details'].append('Arabic name OK')
        else:
            if pd.notna(ar) and str(ar).strip():
                res['details'].append('Arabic name present')
            else:
                res['details'].append('Arabic name not required')
        if pd.notna(en) and str(en).strip():
            en_clean = enhanced_cache.get_clean_text(str(en))
            if len(en_clean) < 3:
                res['warnings'].append('English name too short')
                res['details'].append('English name short')
                res['score_deduction'] += 3
            else:
                res['details'].append('English name OK')
        else:
            res['warnings'].append('Missing English name')
            res['details'].append('English name recommended')
            res['score_deduction'] += 5
        return res

    def _validate_numeric_fields(self, row: pd.Series) -> Dict[str, Any]:
        res = {"passed": True, "issues": [], "warnings": [], "details": [], "score_deduction": 0}
        rooms = row.get('عدد الغرف')
        if pd.notna(rooms):
            try:
                rooms_num = float(rooms)
                if not (1 <= rooms_num <= 6000):
                    res['issues'].append(f'Room count out of range: {rooms_num}')
                    res['details'].append(f'Room count {rooms_num} outside (1-6000)')
                    res['score_deduction'] += 15
                    res['passed'] = False
                else:
                    res['details'].append(f'Room count {int(rooms_num)} OK')
            except (ValueError, TypeError):
                res['issues'].append('Invalid room count')
                res['details'].append(f'Room count not numeric: {rooms}')
                res['score_deduction'] += 10
                res['passed'] = False
        floors = row.get('عدد الأدوار')
        rooms_num_opt: Optional[float] = None
        try:
            rooms_num_opt = float(rooms) if pd.notna(rooms) else None
        except Exception:
            rooms_num_opt = None
        if pd.notna(floors):
            try:
                floors_num = float(floors)
                if floors_num <= 0:
                    res['issues'].append(f'Invalid floors: {floors_num}')
                    res['details'].append(f'Floors must be > 0: {floors_num}')
                    res['score_deduction'] += 10
                    res['passed'] = False
                elif rooms_num_opt and floors_num > rooms_num_opt:
                    res['warnings'].append(f'Floors > rooms: {floors_num} > {rooms_num_opt}')
                    res['details'].append(f'Floors exceed rooms')
                    res['score_deduction'] += 5
                else:
                    res['details'].append(f'Floors {int(floors_num)} OK')
            except (ValueError, TypeError):
                res['issues'].append('Invalid floor count')
                res['details'].append(f'Floors not numeric: {floors}')
                res['score_deduction'] += 8
        beds = row.get('عدد الأسرة')
        if pd.notna(beds):
            try:
                beds_num = float(beds)
                if beds_num <= 0:
                    res['issues'].append(f'Invalid beds: {beds_num}')
                    res['details'].append(f'Beds must be > 0: {beds_num}')
                    res['score_deduction'] += 10
                    res['passed'] = False
                elif rooms_num_opt and beds_num > rooms_num_opt * 4:
                    res['warnings'].append('High beds/room ratio')
                    res['details'].append(f'Beds/room {beds_num/rooms_num_opt:.1f}')
                    res['score_deduction'] += 3
                else:
                    res['details'].append(f'Beds {int(beds_num)} OK')
            except (ValueError, TypeError):
                res['issues'].append('Invalid bed count')
                res['details'].append(f'Beds not numeric: {beds}')
                res['score_deduction'] += 8
        return res

    def _validate_required_fields(self, row: pd.Series) -> Dict[str, Any]:
        res = {"passed": True, "issues": [], "warnings": [], "details": [], "score_deduction": 0}
        entity_id = row.get('Entity ID')
        if pd.isna(entity_id) or not str(entity_id).strip():
            res.update({"passed": False, "issues": ['Missing Entity ID'], "details": ['Entity ID required'], "score_deduction": 30})
        else:
            res['details'].append('Entity ID present')
        visit_label = row.get('Visit_Label')
        if pd.isna(visit_label) or not str(visit_label).strip():
            res['warnings'].append('Missing Visit Label')
            res['details'].append('Visit Label missing')
            res['score_deduction'] += 10
        else:
            res['details'].append('Visit Label present')
        return res

    def _validate_data_formats(self, row: pd.Series) -> Dict[str, Any]:
        res = {"passed": True, "issues": [], "warnings": [], "details": [], "score_deduction": 0}
        tourism = row.get('رخصة السياحة')
        if pd.notna(tourism) and str(tourism).strip():
            s = str(tourism).strip()
            if len(s) < 3:
                res['warnings'].append('Tourism license too short')
                res['details'].append('Tourism license may be invalid')
                res['score_deduction'] += 3
            else:
                res['details'].append('Tourism license format OK')
        municipal = row.get('رخصة بلدي')
        if pd.notna(municipal) and str(municipal).strip():
            s = str(municipal).strip()
            if len(s) < 3:
                res['warnings'].append('Municipal license too short')
                res['details'].append('Municipal license may be invalid')
                res['score_deduction'] += 3
            else:
                res['details'].append('Municipal license format OK')
        return res

    def validate_data_quality(self, row: pd.Series) -> Dict[str, Any]:
        result = {"data_quality_status": "Passed", "data_quality_issues": [], "data_quality_warnings": [], "detailed_comments": [], "quality_score": 100.0, "validation_analysis": {}}
        score = 100.0
        rules = {
            'coordinates': self._validate_coordinates,
            'facility_names': self._validate_facility_names,
            'numeric_fields': self._validate_numeric_fields,
            'required_fields': self._validate_required_fields,
            'data_formats': self._validate_data_formats,
        }
        for name, fn in rules.items():
            try:
                rr = fn(row)
                result['validation_analysis'][name] = rr
                result['data_quality_issues'].extend(rr['issues'])
                result['data_quality_warnings'].extend(rr['warnings'])
                result['detailed_comments'].extend(rr['details'])
                score -= rr['score_deduction']
            except Exception as e:
                result['detailed_comments'].append(f"Error in {name}: {e}")
                score -= 5
        result['quality_score'] = max(0.0, score)
        if result['quality_score'] < 50:
            result['data_quality_status'] = 'Failed'
        elif result['quality_score'] < 75 or result['data_quality_warnings']:
            result['data_quality_status'] = 'Manual Check'
        else:
            result['data_quality_status'] = 'Passed'
        return result


def enhanced_apply_validation_filters(df: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
    df_flags = df.copy()
    required = ['Visit_Label', 'حالة التقرير']
    if any(col not in df.columns for col in required):
        df_flags['meets_validation_criteria'] = False
        df_flags['filter_reason'] = 'Missing required columns'
        return pd.DataFrame(), df_flags
    visit_ok = df['Visit_Label'].notna() & (df['Visit_Label'].astype(str).str.strip() != '')
    report_ok = df['حالة التقرير'].astype(str).str.strip() == 'مقبولة من المشرف'
    acc_ok = True
    if 'هل المنشأة تقدم خدمات المبيت اليومي؟' in df.columns:
        acc = df['هل المنشأة تقدم خدمات المبيت اليومي؟'].astype(str).str.strip()
        acc_ok = acc.isin(['نعم', 'لا'])
    meets = visit_ok & report_ok & acc_ok
    df_flags['meets_validation_criteria'] = meets
    df_flags['filter_reason'] = np.where(meets, 'Meets validation criteria', 'Does not meet validation criteria')
    filtered = df[meets].copy()
    return filtered, df_flags


def run_business_rules_workflow(main_file: str, snapshot_file: Optional[str] = None, gr_file: Optional[str] = None, use_parallel: bool = True, n_workers: Optional[int] = None, distance_threshold: float = 300.0) -> pd.DataFrame:
    start_ts = time.time()
    mapper = EnhancedColumnMapper()
    main_df_raw = pd.read_excel(main_file)
    main_df = mapper.map_columns(main_df_raw, 'main')
    snapshot_df = pd.DataFrame()
    if snapshot_file and os.path.exists(snapshot_file):
        snapshot_df = mapper.map_columns(pd.read_excel(snapshot_file), 'snapshot')
    gr_df = pd.DataFrame()
    if gr_file and os.path.exists(gr_file):
        gr_df = mapper.map_columns(pd.read_excel(gr_file), 'gr')
    filtered_df, df_flags = enhanced_apply_validation_filters(main_df)
    if filtered_df.empty:
        out_path = "business_rules_filter_analysis.xlsx"
        with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
            df_flags.to_excel(writer, sheet_name='Filter_Analysis', index=False)
        return df_flags
    detector = EnhancedDuplicateDetector(distance_threshold)
    detector.preprocess_snapshot_data(snapshot_df)
    detector.preprocess_gr_data(gr_df)
    consistency = EnhancedConsistencyChecker(distance_threshold)
    consistency.detector = detector
    classifier = EnhancedBusinessRuleClassifier()
    data_quality = EnhancedCommentBasedValidator()

    result_df = df_flags.copy()
    cols = [
        'business_validation_status', 'consistency_warnings', 'business_rule_status', 'data_quality_status',
        'scores', 'comments', 'recommendation', 'step_analysis', 'processing_time_ms'
    ]
    for c in cols:
        if c not in result_df.columns:
            result_df[c] = ''
    result_df['processing_time_ms'] = np.nan

    rows = list(filtered_df.iterrows())

    def process_one(idx_row):
        idx, row = idx_row
        t0 = time.time()
        step3 = consistency.check_consistency(row, snapshot_df, gr_df)
        step4 = classifier.classify_record(row)
        step5 = data_quality.validate_data_quality(row)
        warnings = step3.get('consistency_warnings', [])
        status = 'Passed'
        if step4['business_rule_status'] == 'Failed' or step5['data_quality_status'] == 'Failed':
            status = 'Failed'
        elif step4['business_rule_status'] == 'Manual Check' or step5['data_quality_status'] == 'Manual Check' or warnings:
            status = 'Manual Check'
        rec = 'Approve' if status == 'Passed' else ('Manual review' if status == 'Manual Check' else 'Fix issues')
        scores = {
            'data_quality_score': step5['quality_score'],
            'business_compliance_score': step4['compliance_score'],
            'consistency_score': step3['overall_consistency_score'],
            'overall_score': float(np.mean([step5['quality_score'], step4['compliance_score'], step3['overall_consistency_score']])),
        }
        comments = ' | '.join(step3.get('consistency_warnings', []) + step4.get('detailed_comments', []) + step5.get('detailed_comments', []))
        step_analysis = json.dumps({'consistency': step3, 'business_rules': step4, 'data_quality': step5}, ensure_ascii=False, default=str)
        elapsed_ms = (time.time() - t0) * 1000.0
        return idx, {
            'business_validation_status': status,
            'consistency_warnings': ' | '.join(warnings),
            'business_rule_status': step4['business_rule_status'],
            'data_quality_status': step5['data_quality_status'],
            'scores': json.dumps(scores, ensure_ascii=False),
            'comments': comments if comments else 'No issues',
            'recommendation': rec,
            'step_analysis': step_analysis,
            'processing_time_ms': float(elapsed_ms),
        }

    results: List[Any] = []
    if use_parallel and len(rows) > 50:
        from concurrent.futures import ThreadPoolExecutor
        n_workers_local = min(os.cpu_count() or 2, 4) if n_workers is None else n_workers
        with ThreadPoolExecutor(max_workers=n_workers_local) as ex:
            for res in ex.map(process_one, rows):
                results.append(res)
    else:
        for r in rows:
            results.append(process_one(r))

    for idx, data in results:
        for k, v in data.items():
            result_df.at[idx, k] = v

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    base = f"business_rules_results_{ts}"
    jsonl_path = f"{base}.jsonl"
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for _, r in result_df.iterrows():
            if r.get('business_validation_status', '') in ('Passed', 'Manual Check', 'Failed'):
                f.write(json.dumps(r.to_dict(), ensure_ascii=False, default=str) + "\n")
    excel_path = f"{base}.xlsx"
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        result_df.to_excel(writer, sheet_name='Results', index=False)
        validated = result_df[result_df['business_validation_status'].isin(['Passed', 'Manual Check', 'Failed'])]
        if not validated.empty:
            validated.to_excel(writer, sheet_name='Validated', index=False)
        for status in ['Passed', 'Manual Check', 'Failed']:
            sub = validated[validated['business_validation_status'] == status]
            if not sub.empty:
                sub.to_excel(writer, sheet_name=status.replace(' ', '_'), index=False)
        perf = pd.DataFrame([
            ["Total Records", len(result_df)],
            ["Validated Records", int(validated.shape[0]) if 'validated' in locals() else 0],
            ["Cache Hit Rate %", f"{enhanced_cache.get_stats()['hit_rate_percent']:.1f}"],
            ["Total Time s", f"{(time.time()-start_ts):.2f}"],
        ], columns=["Metric", "Value"])
        perf.to_excel(writer, sheet_name='Performance', index=False)
    with open(f"{base}_stats.json", 'w', encoding='utf-8') as f:
        json.dump(enhanced_cache.get_stats() | {"total_time_seconds": round(time.time() - start_ts, 2), "outputs": {"jsonl": jsonl_path, "excel": excel_path}}, f, ensure_ascii=False, indent=2)
    return result_df


def main():
    if len(sys.argv) >= 2:
        main_file = sys.argv[1]
        snapshot_file = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].strip() else None
        gr_file = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3].strip() else None
        use_parallel = len(sys.argv) <= 4 or sys.argv[4].lower() != 'false'
    else:
        print("Provide: main_file [snapshot_file] [gr_file] [use_parallel]")
        return 1
    if not os.path.exists(main_file):
        print(f"Main file not found: {main_file}")
        return 1
    if snapshot_file and not os.path.exists(snapshot_file):
        print(f"Snapshot file not found: {snapshot_file}")
        snapshot_file = None
    if gr_file and not os.path.exists(gr_file):
        print(f"Golden record file not found: {gr_file}")
        gr_file = None
    try:
        _ = run_business_rules_workflow(main_file, snapshot_file, gr_file, use_parallel=use_parallel)
        print("Business rules validation completed.")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
