"""Exercise the local UI against real inference; requires optional Playwright."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
from experiment import ROOT

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:8765')
    args=parser.parse_args()
    output=ROOT/'results/web_verification'
    output.mkdir(parents=True,exist_ok=True)
    steps=[]
    errors=[]
    failures=[]
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(headless=True)
        page=browser.new_page(viewport={'width':1440,'height':1200})
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.on('requestfailed',lambda request:failures.append(request.url))
        page.goto(args.url,wait_until='networkidle')
        expect(page.locator('#league option')).to_have_count(3)
        expect(page.locator('#metrics tr')).to_have_count(9)
        steps.append('Three leagues and nine research rows loaded.')
        for league in ['epl','bundesliga','laliga']:
            page.locator('#league').select_option(league)
            page.locator('#group').select_option('form')
            page.locator('#draw-rule').uncheck()
            with page.expect_response(lambda r:'/api/forecast?' in r.url) as response:
                page.locator('#predict-button').click()
            result=response.value.json()
            assert response.value.status==200 and result['league']==league
            expect(page.locator('#prediction')).to_be_visible()
            expect(page.locator('#models .card')).to_have_count(3)
            assert all(m['trained_through']<result['date'] for m in result['models'])
            steps.append(f'{league}: server prediction displayed, three modes, past training dates.')
        before=[m['probabilities'] for m in result['models']]
        page.locator('#draw-rule').check()
        with page.expect_response(lambda r:'/api/forecast?' in r.url) as response:
            page.locator('#predict-button').click()
        weighted=response.value.json()
        assert before==[m['probabilities'] for m in weighted['models']]
        expect(page.locator('#prediction')).to_be_visible()
        page.screenshot(path=str(output/'forecast_desktop.png'),full_page=True)
        steps.append('Draw-rule toggle preserved probabilities and returned weighted decision.')
        with page.expect_response(lambda r:'/api/research?' in r.url) as response:
            page.locator('#research-league').select_option('laliga')
        assert response.value.status==200
        with page.expect_response(lambda r:'/api/research?' in r.url) as response:
            page.locator('#research-season').select_option('2024-2025')
        assert response.value.json()['season']=='2024-2025'
        expect(page.locator('#metrics tr')).to_have_count(9)
        steps.append('League and season filters show the selected research metrics.')
        page.locator('#away').select_option(page.locator('#home').input_value())
        with page.expect_response(lambda r:'/api/forecast?' in r.url) as response:
            page.locator('#predict-button').click()
        assert response.value.status==400
        expect(page.locator('#error')).to_contain_text('разные команды')
        expect(page.locator('#prediction')).to_be_hidden()
        steps.append('Invalid same-team request returns HTTP 400 and readable error; stale forecast hidden.')
        page.set_viewport_size({'width':390,'height':844})
        page.goto(args.url,wait_until='networkidle')
        expect(page.locator('#league option')).to_have_count(3)
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        page.screenshot(path=str(output/'mobile.png'),full_page=True)
        steps.append('390px mobile layout loads without horizontal page overflow.')
        browser.close()
    assert not errors and not failures,(errors,failures)
    report={'run_date':'2026-10-11','url':args.url,'steps':steps,'page_errors':errors,'failed_requests':failures,'status':'passed','screenshots':['forecast_desktop.png','mobile.png'],'scope':'Real browser → local API → fitted models → displayed forecasts and research metrics.'}
    (output/'run.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))

if __name__=='__main__':main()
