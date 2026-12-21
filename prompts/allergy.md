FHIR R4 AllergyIntolerance, main elements:
- clinicalStatus: {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical", "code": "active" | "inactive" | "resolved"}]}
- verificationStatus: {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/allergyintolerance-verification", "code": "unconfirmed" | "confirmed" | "refuted" | "entered-in-error"}]}
- category: list of food | medication | environment | biologic
- code: {"coding": [{"system": uri, "code": string, "display": string}], "text": string}. For "no known allergy" use SNOMED CT 716186003.
- patient (required): {"reference": "Patient/<id>"}
- recordedDate: date or dateTime, format YYYY-MM-DD
