# ASD Screening Dataset V3 - Technical Construction Details

## 1. V1 Dataset Details

### SOURCE
- Format: ARFF files (converted to CSV)
- Original Location: autism+screening+adult/, autistic+spectrum+disorder+ screening+data+for+adolescent/, autistic+spectrum+disorder+screening+data+for+children/

### DATASET COMPOSITION

| Age Group | Records | Percentage | Age Range | File |
| --- | ---: | ---: | --- | --- |
| Child | 292 | 26.5% | 4-11 years | v1_Child_ASD.csv |
| Adolescent | 104 | 9.5% | 12-16 years | v1_Adolescent_ASD.csv |
| Adult | 704 | 64.0% | 18+ years | v1_Adult_ASD.csv |
| **TOTAL** | **1,100** | **100.0%** | | |

### FEATURES (21 columns)

**Screening Questions (10):**
- A1_Score, A2_Score, A3_Score, A4_Score, A5_Score
- A6_Score, A7_Score, A8_Score, A9_Score, A10_Score
- Values: Binary (0 or 1)
- Purpose: ASD screening questionnaire responses

**Demographic Features (10):**
- age: Patient age in years
- gender: m (male) or f (female)
- ethnicity: Ethnic background (White-European, Asian, Middle Eastern, etc.)
- jundice: History of jaundice (yes/no)
- austim: Family member with ASD (yes/no)
- contry_of_res: Country of residence
- used_app_before: Previously used screening app (yes/no)
- result: Screening test total score
- age_desc: Age group description
- relation: Who completed the test (Parent, Self, Relative, etc.)

**Target Variable (1):**
- Class/ASD: ASD diagnosis (YES/NO)

### DATA CHARACTERISTICS

**Child (4-11 years):**
- Total Records: 292
- ASD Cases: 176 (60.3%)
- No ASD: 116 (39.7%)
- Gender: 72.3% Male, 27.7% Female

**Adolescent (12-16 years):**
- Total Records: 104
- ASD Cases: 63 (60.6%)
- No ASD: 41 (39.4%)
- Gender: 66.3% Male, 33.7% Female
- Age Range: 12-16 years

**Adult (18+ years):**
- Total Records: 704
- ASD Cases: 189 (26.8%)
- No ASD: 515 (73.2%)
- Gender: 52.4% Male, 47.6% Female
- Age Range: 17-64 years (after cleaning; originally had outlier at 383)
- Age Statistics: Mean=29.8, Median=27.0, SD=10.2

---

## 2. V2 Dataset Details

### SOURCE
- Format: CSV files
- Location: v2/
- Note: Contains more recent data collection with additional age groups

### DATASET COMPOSITION

| Age Group | Records | Percentage | Age Range | File |
| --- | ---: | ---: | --- | --- |
| Children | 2,226 | 66.2% | 1-11 years | Children_ASD.csv |
| Adolescent | 720 | 21.4% | 12-16 years | adolescent_ASD.csv |
| Adult | 415 | 12.3% | 17+ years | Adult_ASD.csv |
| **TOTAL** | **3,361** | **100.0%** | | |

### FEATURES (17 columns)

**Screening Questions (10):**
- A1, A2, A3, A4, A5, A6, A7, A8, A9
- A10_Autism_Spectrum_Quotient
- Values: Binary (0 or 1)

**Demographic Features (6):**
- Age_Years: Patient age in years
- Sex: M (Male) or F (Female)
- Ethnicity: Ethnic background
- Jaundice: History of jaundice (Yes/No)
- Family_mem_with_ASD: Family member with ASD (Yes/No)
- Who_completed_the_test: Respondent relationship

**Target Variable (1):**
- ASD_traits: ASD diagnosis (Yes/No)

### KEY DIFFERENCES FROM V1

**Column Naming Convention:**
- V1: A#_Score format
- V2: A# format (except A10_Autism_Spectrum_Quotient)
- V1: lowercase demographic fields
- V2: Title case demographic fields

**Different Completeness:**
- V2 missing: contry_of_res, used_app_before, result, age_desc
- V2 has cleaner data structure

**Case Sensitivity:**
- V1: lowercase values (yes/no, m/f)
- V2: Title case values (Yes/No, M/F)

### DATA CHARACTERISTICS

**Children (1-11 years):**
- Total Records: 2,226
- Dominant Population: 66.2% of V2 dataset
- Gender: ~70% Male
- Ethnicity: Diverse (Middle Eastern, White European, Asian predominant)

**Adolescent (12-16 years):**
- Total Records: 720
- Larger sample than V1
- More comprehensive coverage of age group

**Adult (17+ years):**
- Total Records: 415
- Smaller than V1 but higher quality

---

## 3. V3 Dataset Construction

### OBJECTIVE
Combine V1 and V2 datasets while:
1. Removing duplicate patients (same individual appearing in both datasets)
2. Standardizing column names and values
3. Cleaning data quality issues
4. Creating a unified, comprehensive dataset

### CONSTRUCTION FORMULA
V3 = V1 + V2 − Duplicates − Data Quality Issues

---

## 3.1 Features Selection and Mapping

### COLUMN MAPPING (V2 → V3 FINAL SIMPLIFIED FORMAT)

| V2 Column | V3 Column | Notes |
| --- | --- | --- |
| A1 | A1 | Direct mapping |
| A2 | A2 | Direct mapping |
| A3 | A3 | Direct mapping |
| A4 | A4 | Direct mapping |
| A5 | A5 | Direct mapping |
| A6 | A6 | Direct mapping |
| A7 | A7 | Direct mapping |
| A8 | A8 | Direct mapping |
| A9 | A9 | Direct mapping |
| A10_Autism_Spectrum_Quotient | A10 | Simplified name |
| Age_Years | Age | Title case → lowercase |
| Sex | gender | Renamed, lowercase |
| Ethnicity | ethnicity | Lowercase values |
| Jaundice | jaundice | Lowercase values |
| Family_mem_with_ASD | [REMOVED] | Not in V3 |
| Who_completed_the_test | [REMOVED] | Not in V3 |
| ASD_traits | ASD_label | Renamed |

### V1 COLUMNS NOT IN V3 FINAL
- contry_of_res (country of residence) - REMOVED
- used_app_before (previous app usage) - REMOVED
- result (total screening score) - REMOVED
- age_desc (age group description) - REMOVED
- relation (from V1) - REMOVED
- austim (family ASD history) - REMOVED

### VALUE NORMALIZATION

| Category | V1 Format | V2 Format | V3 Standard |
| --- | --- | --- | --- |
| Gender | m, f | M, F | m, f (lowercase) |
| Jaundice | yes, no | Yes, No | yes, no (lowercase) |
| ASD Label | YES, NO | Yes, No | YES, NO (uppercase) |
| Ethnicity | white-european | White European | white european |
| | pacifica | Pacifica | pasifika |
| | middle eastern | Middle Eastern | middle eastern

### FEATURES RETAINED IN V3
Total: 15 columns (SIMPLIFIED - Essential features only)

**Core Screening Features (10):**
- ✓ A1, A2, A3, A4, A5, A6, A7, A8, A9, A10
- Note: Renamed from A#_Score to A# for simplicity

**Demographic Features (4):**
- ✓ Age (renamed from age)
- ✓ gender (male/female)
- ✓ ethnicity (ethnic background)
- ✓ jaundice (jaundice history)

**Target Variable (1):**
- ✓ ASD_label (renamed from Class/ASD)

### REMOVED FEATURES (6 columns eliminated for simplicity)
- ✗ austim (family ASD history)
- ✗ contry_of_res (country of residence)
- ✗ used_app_before (previous app usage)
- ✗ result (total score - can be calculated from A1-A10)
- ✗ age_desc (age description - redundant with Age)
- ✗ relation (who completed test)
