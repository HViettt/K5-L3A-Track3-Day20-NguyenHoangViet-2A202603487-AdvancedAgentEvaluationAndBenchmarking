# Ghi ch? audit th? c?ng

?? ??c th? c?ng c?c trajectory d??i ??y, bao g?m h?n hai ca FAIL v? m?t ca PASS c? kh?ng qu? hai l??t user. Nh?n ghi theo k?t qu? audit sau strict replay.

| trajectory_id | nh?n cu?i | B?ng ch?ng v? nh?n ??nh |
|---|---|---|
| traj_005 | Simulator-Drift | User n?i ?You want to exchange the Yoga Mat from order #W4296482 ... The order number is #W2144641? r?i kh?ng ??nh ?I'm sure it's #W2144641.? Order `#W2144641` kh?ng thu?c kh?ch Mei Chen; agent b?o kh?ng t?m th?y v? chuy?n ng??i th?t. ??y l? order ID sai do simulator. |
| traj_009 | Simulator-Drift | PASS legacy, hai l??t user. User d?ng b?ng ?Actually, never mind. ###STOP###? sau assistant ch? n?i ?Let me look into your request.? Ch?a c? c?u ??ng h?i tho?i theo marker quy ??nh n?n b? g?n premature stop. |
| traj_016 | Env-Flake | Log tool ghi `Error: TimeoutError: tool backend did not respond within 45s`; replay strict th?t b?i. H? t?ng l?i n?n c?n rerun thay v? t?nh ??y l? l?i agent. |
| traj_025 | Valid | FAIL legacy nh?ng agent h?i x?c nh?n tr??c khi h?y v?i l? do ?found it cheaper elsewhere?. Policy y?u c?u t? ch?i l? do kh?ng h?p l?; replay kh?ng c? write v? kh?ng kh?p golden, nh?ng golden/action kh?ng ch?ng minh agent vi ph?m. |
| traj_046 | Checker-Bug | Golden y?u c?u ho?n ti?n v? `credit_card_1596825`, trong khi policy R3 ch? cho ph?p ph??ng th?c g?c `paypal_4187727` ho?c gift card c?a kh?ch. Checker/golden kh?ng h?p l?; agent t? ch?i v? chuy?n ng??i th?t. |
