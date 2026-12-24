import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests/e2e',
  fullyParallel:false,
  workers:1,
  timeout:300_000,
  expect:{timeout:10_000},
  reporter:'list',
  use:{
    baseURL:process.env.WAYBILL_E2E_URL ?? 'http://127.0.0.1:8080',
    viewport:{width:1920,height:1080},
    timezoneId:'Europe/Moscow',
    actionTimeout:15_000,
    trace:'off', screenshot:'off', video:'off',
  },
})
