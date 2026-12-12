# GCIPL Normative Calculator (research prototype)

`gcipl_calculator.html` is a single self-contained page. It scores a GCIPL thickness against
control-only norms (GCIPL ~ age + sex) from Krämer 2024, Boudriot 2022 or Boudriot 2024, or against
norms fitted to a site's own pasted controls (GCIPL ~ age). It takes one or both eyes, scores the
mean, and raises a research flag for an inter-eye difference of 4 µm or more (the 2024 McDonald OCT
threshold, which supports optic nerve injury, not an MS diagnosis). It warns
when the scan's device or software does not match the reference, and when a scan fails the
OSCAR-IB quality criteria, the eye has another cause of GCIPL loss (glaucoma, other optic
neuropathy, macular disease), or optic neuritis was in the last 6 months. The coefficients come from
FINDINGS_LOG §17 (F), and the guidance text comes from §16 to §18. There is no visit-trend chart,
because §18 found no difference in GCIPL change over time between MS and controls. It does not
convert between devices: the published Spectralis-to-Cirrus equation (Kenney et al., J
Neuroophthalmol 2022) gives values about 25 µm below the Cirrus controls in Boudriot 2022 when
applied to the Krämer 6 mm-grid norm. We could not confirm that the Krämer value is the Spectralis
quantity the equation was fitted on, so we did not assume conversion gives comparable norms. It is
not a diagnostic device, and performance figures on the page are retrospective estimates. Version
1.4 (28 October 2026) reworded the inter-eye result as a research flag.

Algorithm versions behind each built-in norm: Krämer, Heidelberg Spectralis device segmentation
with manual correction (6 mm ETDRS grid); Boudriot 2022, Zeiss Cirrus 5000 device GCIPL
(elliptical annulus); Boudriot 2024, Iowa Reference Algorithms 3.8.0 (GCL + IPL, ETDRS grid).
