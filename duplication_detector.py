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
        self.guid_parse_cache: Dict[str, List[str]] = {}
        self.license_comparison_cache: Dict[Any, Dict[str, Any]] = {}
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

    def parse_guids_cached(self, text: Optional[Any]) -> List[str]:
        if text in self.guid_parse_cache:
            self.cache_hits += 1
            return self.guid_parse_cache[text]  # type: ignore[index]
        self.cache_misses += 1
        if pd.isna(text) or not text:
            guids: List[str] = []
        else:
            text_str = str(text).strip()
            guid_patterns = [
                r"\{[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\}",
                r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}",
            ]
            all_guids: List[str] = []
            for pattern in guid_patterns:
                matches = re.findall(pattern, text_str)
                all_guids.extend(matches)
            guids = list(set([guid.replace("{", "").replace("}", "") for guid in all_guids]))
        self.guid_parse_cache[text] = guids  # type: ignore[index]
        return guids

    def get_stats(self) -> Dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        return {
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate_percent": (self.cache_hits / total * 100) if total else 0.0,
            "fuzzy_cache_size": len(self.fuzzy_cache),
            "text_clean_cache_size": len(self.text_clean_cache),
            "guid_parse_cache_size": len(self.guid_parse_cache),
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
            'تكرار رخص السياحة': ['تكرار رخص السياحة', 'tourism_duplicates', 'duplicate_tourism', 'تكرارات السياحة', 'مكرر سياحة'],
            'تكرار رخص البلدية': ['تكرار رخص البلدية', 'municipal_duplicates', 'duplicate_municipal', 'تكرارات البلدية', 'مكرر بلدي'],
            'Visit_Label': ['visit_label', 'visitlabel'],
            'حالة التقرير': ['حالة التقرير', 'report_status', 'status']
        }
        self.snapshot_patterns = {
            'ENTITY_ID': ['entity_id', 'entityid', 'id'],
            'GLOBAL_GUID': ['global_guid', 'globalid', 'guid'],
            'arabic_sentences': ['arabic_sentences', 'arabic_name', 'name_arabic'],
            'english_sentences': ['english_sentences', 'english_name', 'name_english'],
            'LAT_INSPECTION': ['lat_inspection', 'latitude', 'lat', 'y'],
            'LNG_INSPECTION': ['lng_inspection', 'longitude', 'lng', 'lon', 'x'],
            'TLG_FULL_LICENSING_NUMBER': ['tlg_full_licensing_number', 'tourism_license', 'tourism_lic', 'tourist_license'],
            'BALADY_LICENSE_NUMBER_INSPECTION': ['balady_license_number_inspection', 'balady_number', 'municipal_license']
        }
        self.gr_patterns = {
            'entity_id': ['entity_id', 'entityid', 'id'],
            'arabic_sentences': ['arabic_sentences', 'arabic_name', 'name_arabic'],
            'english_sentences': ['english_sentences', 'english_name', 'name_english'],
            'x': ['x', 'longitude', 'lng', 'lon'],
            'y': ['y', 'latitude', 'lat'],
            'Tourism_License': ['tourism_license', 'tourist_license'],
            'Balady_Number': ['balady_number', 'municipal_license', 'balady_license']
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
    def __init__(self, similarity_threshold: float = 50.0, distance_threshold: float = 300.0):
        self.similarity_threshold = similarity_threshold
        self.distance_threshold = distance_threshold
        self.snapshot_spatial_index: Optional[Dict[str, Any]] = None
        self.gr_spatial_index: Optional[Dict[str, Any]] = None
        self.tourism_license_index: Dict[str, List[int]] = {}
        self.municipal_license_index: Dict[str, List[int]] = {}
        self.total_comparisons = 0
        self.successful_matches = 0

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
        self.tourism_license_index.clear()
        self.municipal_license_index.clear()
        for idx, row in gr_df.iterrows():
            tourism_license = row.get('Tourism_License', '')
            if pd.notna(tourism_license) and str(tourism_license).strip():
                key = enhanced_cache.get_clean_text(str(tourism_license))
                if key:
                    self.tourism_license_index.setdefault(key, []).append(idx)
            municipal_license = row.get('Balady_Number', '')
            if pd.notna(municipal_license) and str(municipal_license).strip():
                key = enhanced_cache.get_clean_text(str(municipal_license))
                if key:
                    self.municipal_license_index.setdefault(key, []).append(idx)

    def find_nearby_records(self, main_lat: float, main_lon: float, spatial_index: dict, threshold: float = 300.0) -> List[Dict[str, Any]]:
        if not spatial_index or pd.isna(main_lat) or pd.isna(main_lon):
            return []
        distances = enhanced_vectorized_distance([main_lat]*len(spatial_index['lats']), [main_lon]*len(spatial_index['lons']), spatial_index['lats'], spatial_index['lons'])
        mask = distances <= threshold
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

    def compare_licenses(self, license1: Optional[Any], license2: Optional[Any], status1: Optional[Any] = None, status2: Optional[Any] = None) -> Dict[str, Any]:
        key = (str(license1), str(license2), str(status1), str(status2))
        if key in enhanced_cache.license_comparison_cache:
            return enhanced_cache.license_comparison_cache[key]
        res = {"are_similar": False, "conflict_type": None, "notes": [], "decision_reason": "", "confidence_score": 0.0}
        l1 = enhanced_cache.get_clean_text(license1) if license1 else ""
        l2 = enhanced_cache.get_clean_text(license2) if license2 else ""
        s1 = enhanced_cache.get_clean_text(status1) if status1 else ""
        s2 = enhanced_cache.get_clean_text(status2) if status2 else ""
        if not l1 and not l2:
            res.update({"are_similar": True, "notes": ["Both NULL"], "decision_reason": "Both NULL", "confidence_score": 0.9})
        elif (not l1 and l2) or (l1 and not l2):
            res.update({"are_similar": True, "notes": ["One NULL"], "decision_reason": "One NULL", "confidence_score": 0.7})
        elif l1 and l2:
            if l1 == l2:
                if s1 and s2:
                    s1l, s2l = s1.lower(), s2.lower()
                    if ("active" in s1l and "inactive" in s2l) or ("inactive" in s1l and "active" in s2l):
                        res.update({"are_similar": True, "conflict_type": "status_mismatch", "notes": ["Same license, status mismatch"], "decision_reason": "Status mismatch", "confidence_score": 0.8})
                    elif "active" in s1l and "active" in s2l:
                        res.update({"are_similar": False, "conflict_type": "different_active_licenses", "notes": ["Same license, both Active"], "decision_reason": "Both active", "confidence_score": 0.6})
                    else:
                        res.update({"are_similar": True, "notes": ["Exact license match"], "decision_reason": "Exact match", "confidence_score": 0.95})
                else:
                    res.update({"are_similar": True, "notes": ["Exact license match"], "decision_reason": "Exact match", "confidence_score": 0.9})
            else:
                sim = enhanced_cache.get_fuzzy_similarity(l1, l2)
                if sim >= 85:
                    res.update({"are_similar": True, "conflict_type": "similar_licenses", "notes": [f"Very similar ({sim:.1f}%)"], "decision_reason": "Possible typo", "confidence_score": 0.6})
                else:
                    if s1 and s2 and ("active" in s1.lower() and "active" in s2.lower()):
                        res.update({"are_similar": False, "conflict_type": "different_active_licenses", "notes": ["Different licenses, both Active"], "decision_reason": "Not duplicate", "confidence_score": 0.95})
                    else:
                        res.update({"are_similar": False, "notes": ["Different license numbers"], "decision_reason": "Different numbers", "confidence_score": 0.8})
        enhanced_cache.license_comparison_cache[key] = res
        return res

    def find_snapshot_duplicates(self, main_row: pd.Series, snapshot_df: pd.DataFrame) -> Dict[str, Any]:
        out = {"has_duplicates": False, "snapshot_entity_ids": [], "matches": [], "detailed_comments": [], "matching_summary": {}}
        main_entity_id = str(main_row.get('Entity ID', ''))
        all_guids: List[str] = []
        for col in ['تكرار رخص السياحة', 'تكرار رخص البلدية']:
            val = main_row.get(col)
            if pd.notna(val) and str(val).strip():
                parsed = enhanced_cache.parse_guids_cached(val)
                if parsed:
                    all_guids.extend(parsed)
                    out['detailed_comments'].append(f"Parsed {len(parsed)} GUIDs from {col}")
        if not all_guids:
            out['detailed_comments'].append("No duplicate flags found")
            return out
        unique_guids = list(dict.fromkeys(all_guids))
        guid_matches = pd.DataFrame()
        if not snapshot_df.empty and unique_guids:
            braced = [f"{{{g}}}" for g in unique_guids]
            if 'GLOBAL_GUID' in snapshot_df.columns:
                direct = snapshot_df[snapshot_df['GLOBAL_GUID'].isin(braced + unique_guids)]
                if not direct.empty:
                    guid_matches = pd.concat([guid_matches, direct])
                if guid_matches.empty:
                    for g in unique_guids[:5]:
                        pm = snapshot_df[snapshot_df['GLOBAL_GUID'].astype(str).str.contains(g, na=False, regex=False)]
                        if not pm.empty:
                            guid_matches = pd.concat([guid_matches, pm])
            guid_matches = guid_matches.drop_duplicates()
            for idx, snap in guid_matches.iterrows():
                snap_entity_id = str(snap.get('ENTITY_ID', ''))
                if snap_entity_id == main_entity_id:
                    out['detailed_comments'].append(f"Skip same entity {snap_entity_id}")
                    continue
                self.total_comparisons += 1
                ar_sim = enhanced_cache.get_fuzzy_similarity(main_row.get('اسم المنشأة باللغة العربية', ''), snap.get('arabic_sentences', ''))
                en_sim = enhanced_cache.get_fuzzy_similarity(main_row.get('اسم المنشأة باللغة الإنجليزية', ''), snap.get('english_sentences', ''))
                dist = enhanced_vectorized_distance([main_row.get('خط العرض')], [main_row.get('خط الطول')], [snap.get('LAT_INSPECTION')], [snap.get('LNG_INSPECTION')])[0]
                tl_from_snap = snap.get('TLG_FULL_LICENSING_NUMBER') or snap.get('tourism_license') or snap.get('Tourism_License')
                ml_from_snap = snap.get('BALADY_LICENSE_NUMBER_INSPECTION') or snap.get('municipal_license') or snap.get('Balady_Number')
                tl_cmp = self.compare_licenses(main_row.get('رخصة السياحة'), tl_from_snap)
                ml_cmp = self.compare_licenses(main_row.get('رخصة بلدي'), ml_from_snap)
                name_sim = max(ar_sim, en_sim)
                is_name = name_sim >= self.similarity_threshold
                is_close = dist <= self.distance_threshold
                license_support = tl_cmp['are_similar'] or ml_cmp['are_similar']
                criteria_met = int(is_name) + int(is_close) + int(license_support)
                confirmed = criteria_met >= 2
                comment = f"Entity {snap_entity_id} | AR {ar_sim:.1f}% | EN {en_sim:.1f}% | D {dist:.0f}m | C {criteria_met}/3"
                if confirmed:
                    self.successful_matches += 1
                    out['detailed_comments'].append("CONFIRMED: " + comment)
                    out['matches'].append({
                        'snapshot_entity_id': snap_entity_id,
                        'arabic_similarity': ar_sim,
                        'english_similarity': en_sim,
                        'max_name_similarity': name_sim,
                        'distance_meters': float(dist),
                        'criteria_met': criteria_met,
                        'tourism_license_analysis': tl_cmp,
                        'municipal_license_analysis': ml_cmp,
                        'is_confirmed_duplicate': True,
                        'confidence_score': min(criteria_met / 3.0 + 0.1, 1.0),
                    })
                else:
                    out['detailed_comments'].append("REJECTED: " + comment)
        if out['matches']:
            out['has_duplicates'] = True
            out['snapshot_entity_ids'] = [m['snapshot_entity_id'] for m in out['matches']]
            out['matching_summary'] = {
                'total_guids_checked': len(unique_guids),
                'guid_matches_found': int(len(guid_matches)) if 'guid_matches' in locals() else 0,
                'confirmed_duplicates': len(out['matches']),
                'average_confidence': float(np.mean([m['confidence_score'] for m in out['matches']])),
                'highest_name_similarity': float(max([m['max_name_similarity'] for m in out['matches']])),
                'closest_distance': float(min([m['distance_meters'] for m in out['matches']])),
            }
        else:
            out['detailed_comments'].append("No confirmed snapshot duplicates")
        return out


class EnhancedGoldenRecordValidator:
    def __init__(self, similarity_threshold: float = 50.0, distance_threshold: float = 300.0):
        self.similarity_threshold = similarity_threshold
        self.distance_threshold = distance_threshold
        self.detector = EnhancedDuplicateDetector(similarity_threshold, distance_threshold)

    def cross_validate_licenses(self, main_row: pd.Series, gr_df: pd.DataFrame) -> Dict[str, Any]:
        out = {"has_conflicts": False, "gr_entity_ids": [], "conflicts": [], "detailed_comments": [], "validation_summary": {}, "license_analysis": {}}
        main_entity_id = str(main_row.get('Entity ID', ''))
        tourism_license = main_row.get('رخصة السياحة')
        municipal_license = main_row.get('رخصة بلدي')
        conflicts: List[Dict[str, Any]] = []
        if pd.notna(tourism_license) and str(tourism_license).strip():
            key = enhanced_cache.get_clean_text(str(tourism_license))
            indices = self.detector.tourism_license_index.get(key, [])
            out['license_analysis']['tourism'] = {"license_number": key, "matches_found": len(indices), "conflicts": []}
            for idx in indices:
                gr_row = gr_df.loc[idx]
                gr_id = str(gr_row.get('entity_id', ''))
                if gr_id == main_entity_id:
                    continue
                ar = enhanced_cache.get_fuzzy_similarity(main_row.get('اسم المنشأة باللغة العربية', ''), gr_row.get('arabic_sentences', ''))
                en = enhanced_cache.get_fuzzy_similarity(main_row.get('اسم المنشأة باللغة الإنجليزية', ''), gr_row.get('english_sentences', ''))
                dist = enhanced_vectorized_distance([main_row.get('خط العرض')], [main_row.get('خط الطول')], [gr_row.get('y')], [gr_row.get('x')])[0]
                name_sim = max(ar, en)
                if name_sim >= self.similarity_threshold and dist <= self.distance_threshold:
                    info = {"license_type": "Tourism", "license_number": key, "gr_entity_id": gr_id, "arabic_similarity": ar, "english_similarity": en, "distance_meters": float(dist), "is_duplicate": True, "confidence_score": (name_sim/100 + (1 - min(dist/self.distance_threshold, 1))) / 2}
                    conflicts.append(info)
                    out['license_analysis']['tourism']['conflicts'].append(info)
                else:
                    out['detailed_comments'].append(f"No-conflict tourism with GR {gr_id} | AR {ar:.1f}% | EN {en:.1f}% | D {dist:.0f}m")
        if pd.notna(municipal_license) and str(municipal_license).strip():
            key = enhanced_cache.get_clean_text(str(municipal_license))
            indices = self.detector.municipal_license_index.get(key, [])
            out['license_analysis']['municipal'] = {"license_number": key, "matches_found": len(indices), "conflicts": []}
            for idx in indices:
                gr_row = gr_df.loc[idx]
                gr_id = str(gr_row.get('entity_id', ''))
                if gr_id == main_entity_id:
                    continue
                ar = enhanced_cache.get_fuzzy_similarity(main_row.get('اسم المنشأة باللغة العربية', ''), gr_row.get('arabic_sentences', ''))
                en = enhanced_cache.get_fuzzy_similarity(main_row.get('اسم المنشأة باللغة الإنجليزية', ''), gr_row.get('english_sentences', ''))
                dist = enhanced_vectorized_distance([main_row.get('خط العرض')], [main_row.get('خط الطول')], [gr_row.get('y')], [gr_row.get('x')])[0]
                name_sim = max(ar, en)
                if name_sim >= self.similarity_threshold and dist <= self.distance_threshold:
                    info = {"license_type": "Municipal", "license_number": key, "gr_entity_id": gr_id, "arabic_similarity": ar, "english_similarity": en, "distance_meters": float(dist), "is_duplicate": True, "confidence_score": (name_sim/100 + (1 - min(dist/self.distance_threshold, 1))) / 2}
                    conflicts.append(info)
                    out['license_analysis']['municipal']['conflicts'].append(info)
                else:
                    out['detailed_comments'].append(f"No-conflict municipal with GR {gr_id} | AR {ar:.1f}% | EN {en:.1f}% | D {dist:.0f}m")
        if conflicts:
            out['has_conflicts'] = True
            out['conflicts'] = conflicts
            out['gr_entity_ids'] = list({c['gr_entity_id'] for c in conflicts})
            out['validation_summary'] = {
                'total_conflicts': len(conflicts),
                'tourism_conflicts': len([c for c in conflicts if c['license_type'] == 'Tourism']),
                'municipal_conflicts': len([c for c in conflicts if c['license_type'] == 'Municipal']),
                'average_confidence': float(np.mean([c['confidence_score'] for c in conflicts])),
                'conflicting_entities': out['gr_entity_ids']
            }
        else:
            out['validation_summary'] = {"total_conflicts": 0, "tourism_conflicts": 0, "municipal_conflicts": 0, "note": "No conflicts"}
        return out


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


def run_duplication_detection_workflow(main_file: str, snapshot_file: Optional[str] = None, gr_file: Optional[str] = None, use_parallel: bool = True, n_workers: Optional[int] = None, similarity_threshold: float = 50.0, distance_threshold: float = 300.0) -> pd.DataFrame:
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
        out_path = "duplication_filter_analysis.xlsx"
        with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
            df_flags.to_excel(writer, sheet_name='Filter_Analysis', index=False)
        return df_flags
    detector = EnhancedDuplicateDetector(similarity_threshold, distance_threshold)
    detector.preprocess_snapshot_data(snapshot_df)
    detector.preprocess_gr_data(gr_df)
    gr_validator = EnhancedGoldenRecordValidator(similarity_threshold, distance_threshold)
    gr_validator.detector = detector

    result_df = df_flags.copy()
    cols = [
        'duplication_status', 'duplicate_entity_ids_snapshot', 'duplicate_entity_ids_gr',
        'duplicate_sources', 'max_name_similarity', 'closest_distance_meters',
        'details', 'recommendation', 'snapshot_duplicates_count', 'gr_conflicts_count',
        'step_analysis', 'processing_time_ms'
    ]
    for c in cols:
        if c not in result_df.columns:
            result_df[c] = ''
    result_df['max_name_similarity'] = np.nan
    result_df['closest_distance_meters'] = np.nan
    result_df['processing_time_ms'] = np.nan

    rows = list(filtered_df.iterrows())

    def process_one(idx_row):
        idx, row = idx_row
        t0 = time.time()
        step1 = detector.find_snapshot_duplicates(row, snapshot_df)
        step2 = gr_validator.cross_validate_licenses(row, gr_df)
        sources = []
        if step1.get('has_duplicates'):
            sources.append('snapshot')
        if step2.get('has_conflicts'):
            sources.append('golden_record')
        status = 'Duplicate' if sources else 'No Duplicate'
        rec = 'Review for merging/correction' if sources else 'No action needed'
        max_sim = np.nan
        close_dist = np.nan
        if step1.get('matches'):
            max_sim = max([m['max_name_similarity'] for m in step1['matches']])
            close_dist = min([m['distance_meters'] for m in step1['matches']])
        if step2.get('conflicts'):
            sims = [max(c['arabic_similarity'], c['english_similarity']) for c in step2['conflicts']]
            dists = [c['distance_meters'] for c in step2['conflicts']]
            max_sim = np.nanmax([max_sim] + sims) if sims else max_sim
            close_dist = np.nanmin([close_dist] + dists) if dists else close_dist
        details = ' | '.join(step1.get('detailed_comments', []) + step2.get('detailed_comments', []))
        step_analysis = json.dumps({'snapshot': step1, 'golden_record': step2}, ensure_ascii=False, default=str)
        elapsed_ms = (time.time() - t0) * 1000.0
        return idx, {
            'duplication_status': status,
            'duplicate_entity_ids_snapshot': '|'.join(step1.get('snapshot_entity_ids', [])),
            'duplicate_entity_ids_gr': '|'.join(step2.get('gr_entity_ids', [])),
            'duplicate_sources': ','.join(sources),
            'max_name_similarity': float(max_sim) if not pd.isna(max_sim) else np.nan,
            'closest_distance_meters': float(close_dist) if not pd.isna(close_dist) else np.nan,
            'details': details if details else 'No duplicate indicators',
            'recommendation': rec,
            'snapshot_duplicates_count': len(step1.get('snapshot_entity_ids', [])),
            'gr_conflicts_count': len(step2.get('gr_entity_ids', [])),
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
    base = f"duplication_results_{ts}"
    jsonl_path = f"{base}.jsonl"
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for _, r in result_df.iterrows():
            if r.get('duplication_status', '') in ('Duplicate', 'No Duplicate'):
                f.write(json.dumps(r.to_dict(), ensure_ascii=False, default=str) + "\n")
    excel_path = f"{base}.xlsx"
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        result_df.to_excel(writer, sheet_name='Results', index=False)
        validated = result_df[result_df['duplication_status'].isin(['Duplicate', 'No Duplicate'])]
        if not validated.empty:
            validated.to_excel(writer, sheet_name='Validated', index=False)
        dups = validated[validated['duplication_status'] == 'Duplicate'] if not validated.empty else pd.DataFrame()
        if not dups.empty:
            dups.to_excel(writer, sheet_name='Duplicates', index=False)
        perf = pd.DataFrame([
            ["Total Records", len(result_df)],
            ["Validated Records", int(validated.shape[0]) if 'validated' in locals() else 0],
            ["Duplicates", int(dups.shape[0]) if 'dups' in locals() and not dups.empty else 0],
            ["Cache Hit Rate %", f"{enhanced_cache.get_stats()['hit_rate_percent']:.1f}"],
            ["Total Time s", f"{(time.time()-start_ts):.2f}"],
        ], columns=["Metric", "Value"])
        perf.to_excel(writer, sheet_name='Performance', index=False)
    stats = enhanced_cache.get_stats()
    stats.update({
        'total_time_seconds': round(time.time() - start_ts, 2),
        'total_comparisons': detector.total_comparisons,
        'successful_matches': detector.successful_matches,
        'match_rate_percent': (detector.successful_matches / max(detector.total_comparisons, 1)) * 100.0,
        'outputs': {'jsonl': jsonl_path, 'excel': excel_path},
    })
    with open(f"{base}_stats.json", 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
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
        _ = run_duplication_detection_workflow(main_file, snapshot_file, gr_file, use_parallel=use_parallel)
        print("Duplication detection completed.")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
