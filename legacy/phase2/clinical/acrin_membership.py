"""Mark the public I-SPY2 patient IDs from an earlier ACRIN recruitment window."""
import pandas as pd

from ispy_inputs import OUT, external, save, sha


URL = 'https://www.cancerimagingarchive.net/wp-content/uploads/Full-Collection-Ancillary-Patient-Information-file.xlsx'
SOURCE = 'https://www.cancerimagingarchive.net/collection/acrin-6698/'
TRIAL = 'https://jamanetwork.com/journals/jamaoncology/fullarticle/2761193'


def main():
    file = external('TCIA_ACRIN6698_ancillary.xlsx', URL)
    early = pd.read_excel(file, dtype={'I-SPY 2 Research ID':str})
    data = pd.read_csv(OUT/'GSE194040_linked_248.csv', dtype={'ID':str})
    assert early['I-SPY 2 Research ID'].is_unique and data.ID.is_unique
    assert (early['TCIA PATIENT ID'] == ('ACRIN-6698-'+early['I-SPY 2 Research ID'])).all()
    legend = pd.read_excel(file, sheet_name='Table legend', header=None)
    definition = legend[legend[0].eq('I-SPY 2 Research ID')][1].item()
    assert 'patient ID number from I-SPY 2' in definition
    paired = data.merge(early, left_on='ID', right_on='I-SPY 2 Research ID',
                        suffixes=('_GEO','_ACRIN'), validate='one_to_one')
    assert (paired.treatment == 0).all()
    available_hr = paired.hrher4g.notna()
    mapped_hr = paired.hrher4g.str.extract(r'HR ([+-])')[0].map({'+':1,'-':0})
    mapped_her2 = paired.hrher4g.str.extract(r'HER2 ([+-])')[0].map({'+':1,'-':0})
    mapped_pcr = paired.pcr_ACRIN.str.lower().map({'non-pcr':0,'pcr':1})
    available_pcr = mapped_pcr.notna()
    assert mapped_hr.notna().equals(available_hr) and mapped_her2.notna().equals(available_hr)
    flags = data[['ID','arm','platform','batch_adjustment']].copy()
    flags['confirmed_prerandomization_period'] = flags.ID.isin(paired.ID)
    flags.to_csv(OUT/'ACRIN_historical_membership.csv', index=False)
    counts = paired.groupby(['arm','platform','batch_adjustment']).size().rename('n').reset_index()
    save('ACRIN_membership_audit.json', {
        'cohort_information':SOURCE, 'documented_ACRIN_enrollment':'2012-08 to 2015-01',
        'pembrolizumab_window_reference':TRIAL, 'pembrolizumab_enrollment':'2015-11-26 to 2016-11-05',
        'source_workbook':URL, 'sha256':sha(file), 'key':definition,
        'distinct_ACRIN_IDs':len(early), 'matched_I_SPY2_IDs':len(paired),
        'matched_by_arm_and_measurement':counts.to_dict('records'),
        'evaluable_HR_HER2':int(available_hr.sum()),
        'discordant_HR':int((paired.hr[available_hr]!=mapped_hr[available_hr]).sum()),
        'discordant_HER2':int((paired.her2[available_hr]!=mapped_her2[available_hr]).sum()),
        'evaluable_pCR':int(available_pcr.sum()),
        'discordant_pCR':int((paired.pcr_GEO[available_pcr]!=mapped_pcr[available_pcr]).sum()),
        'known_historical_control_pCR_GEO':int(paired.pcr_GEO.sum()),
        'remaining_control_time_status':'unknown',
    })


if __name__=='__main__':
    main()
